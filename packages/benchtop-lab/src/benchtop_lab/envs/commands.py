# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop envs`: list, inspect, watch, export and verify the simulated tasks.

The command functions are thin: they parse options, call `benchtop_sim` and print with `present` or `view`.
Implementations are imported when a command runs, so `benchtop --help` stays fast.
"""

from __future__ import annotations

import difflib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from rich.markup import escape

from benchtop_lab.console import STATUS_GLYPHS, make_console

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_core.video import VideoInfo
    from benchtop_lab.envs.view import SweepEpisode

__all__ = ["envs_app"]

envs_app = typer.Typer(
    name="envs",
    help="List, inspect, watch and export the simulated tasks.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

_TASK_HELP = "Task name, e.g. reach (see: benchtop envs list)."


def _fail(what: str, *, cause: str = "", run: str = "", code: int = 1) -> NoReturn:
    """Print an error (what happened, the likely cause, the next command) to stderr and exit."""
    console = make_console(stderr=True)
    glyph = STATUS_GLYPHS["error"] if console.encoding.lower().startswith("utf") else "x"
    console.print(f"[error]{glyph} {escape(what)}[/error]", soft_wrap=True)
    if cause:
        console.print(f"  {escape(cause)}", soft_wrap=True)
    if run:
        console.print(f"  [muted]Run:[/muted] {escape(run)}", soft_wrap=True)
    raise typer.Exit(code)


def _check_task(name: str) -> None:
    from benchtop_sim import TASKS  # noqa: PLC0415

    if name in TASKS:
        return
    close = difflib.get_close_matches(name, list(TASKS), n=1)
    hint = f"Did you mean {close[0]!r}? " if close else ""
    _fail(
        f"Unknown task {name!r}.",
        cause=f"{hint}Available tasks: {', '.join(sorted(TASKS))}.",
        run=f"benchtop envs show {close[0]}" if close else "benchtop envs list",
        code=2,
    )


def _echo_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, ensure_ascii=not sys.stdout.encoding.lower().startswith("utf")))


@envs_app.command("list")
def list_tasks(
    json_output: Annotated[bool, typer.Option("--json", help="Print the tasks as JSON.")] = False,
) -> None:
    """List every task with its stages, time limit and goal."""
    from benchtop_lab.envs.present import print_task_list, rows_as_json, task_rows  # noqa: PLC0415

    rows = task_rows()
    if json_output:
        _echo_json(rows_as_json(rows))
    else:
        print_task_list(rows, make_console())


@envs_app.command()
def show(
    task: Annotated[str, typer.Argument(help=_TASK_HELP, show_default=False)],
    json_output: Annotated[bool, typer.Option("--json", help="Print the description as JSON.")] = False,
) -> None:
    """Describe a task: observation and action spaces, stages, metrics and workspace regions."""
    _check_task(task)
    from benchtop_lab.envs.present import info_as_json, print_task_info  # noqa: PLC0415
    from benchtop_sim.describe import describe_task  # noqa: PLC0415

    info = describe_task(task)
    if json_output:
        _echo_json(info_as_json(info))
    else:
        print_task_info(info, make_console())


@envs_app.command()
def view(  # noqa: PLR0917 (Typer passes CLI arguments and options as parameters)
    task: Annotated[str, typer.Argument(help=_TASK_HELP, show_default=False)],
    mode: Annotated[
        str,
        typer.Option(
            help="auto: a window when a display exists, else a video. window: MuJoCo's interactive viewer. "
            "video: an MP4 of the sweep.",
        ),
    ] = "auto",
    seed: Annotated[int, typer.Option(min=0, help="Episode seed (the window plays seed, seed+1, ...).")] = 0,
    out: Annotated[
        Path | None,
        typer.Option(help="Video file to write. Default: ./<task>-sweep-seed<seed>.mp4", show_default=False),
    ] = None,
    camera: Annotated[
        list[str] | None,
        typer.Option(help="Camera for the video; repeat to tile several. Default: front and wrist."),
    ] = None,
    height: Annotated[int, typer.Option(min=16, max=1080, help="Video height of each camera, pixels.")] = 240,
    width: Annotated[int, typer.Option(min=16, max=1920, help="Video width of each camera, pixels.")] = 320,
    region: Annotated[
        str, typer.Option(help="Where the episode starts: in_distribution or extrapolation.")
    ] = ("in_distribution"),
    overwrite: Annotated[bool, typer.Option(help="Replace the video file if it exists.")] = False,
) -> None:
    """Watch a task: an interactive viewer when a display exists, else an MP4 of a scripted joint sweep.

    The sweep pans, raises and lowers the arm, rolls the wrist and works the gripper. It shows the scene and
    the robot; it does not solve the task.
    """
    _check_task(task)
    from benchtop_lab.envs.view import detect_display, resolve_mode  # noqa: PLC0415

    if mode not in {"auto", "window", "video"}:
        _fail(
            f"Unknown --mode {mode!r}.", cause="Use auto, window or video.", run=f"benchtop envs view {task}"
        )
    display = detect_display(os.environ, sys.platform)
    try:
        chosen = resolve_mode(mode, display)  # type: ignore[arg-type]  # checked above
    except ValueError as error:
        _fail(
            str(error),
            cause="A window needs a desktop session.",
            run=f"benchtop envs view {task} --mode video",
        )
    console = make_console()
    if chosen == "window":
        if _open_window(task, seed, region, console):
            return
        console.print("[muted]Writing a video instead.[/muted]")
    _write_video(
        task,
        seed=seed,
        out=out or Path(f"{task}-sweep-seed{seed}.mp4"),
        cameras=tuple(camera or ("front", "wrist")),
        size=(height, width),
        region=region,
        overwrite=overwrite,
        console=console,
    )


def _open_window(task: str, seed: int, region: str, console: Console) -> bool:
    """Play the sweep in MuJoCo's viewer. Returns False (with a warning) if the viewer cannot open."""
    from benchtop_lab.envs.view import make_view_env, play_in_viewer  # noqa: PLC0415

    try:
        env = make_view_env(task, region=region, render=False)
    except ValueError as error:
        _fail(str(error), run=f"benchtop envs show {task}")
    try:
        import mujoco.viewer  # noqa: PLC0415

        console.print(
            f"[accent]{escape(task)}[/accent] in MuJoCo's viewer: a scripted sweep from seed {seed}, then "
            "the next seeds. Close the window to stop.",
            soft_wrap=True,
        )
        played = play_in_viewer(env, seed=seed, launch=mujoco.viewer.launch_passive)
    except Exception as error:  # noqa: BLE001 (GLFW and macOS raise assorted errors; fall back to a video)
        glyph = STATUS_GLYPHS["warning"] if console.encoding.lower().startswith("utf") else "!"
        console.print(
            f"[warning]{glyph} The interactive viewer could not open: {escape(str(error))}[/warning]"
        )
        if sys.platform == "darwin":
            console.print(
                f"  [muted]On macOS run it with mjpython:[/muted] mjpython -m benchtop_lab envs view {task}"
            )
        return False
    finally:
        env.close()
    console.print(f"[muted]Played {len(played)} episode(s).[/muted]")
    return True


def _write_video(
    task: str,
    *,
    seed: int,
    out: Path,
    cameras: tuple[str, ...],
    size: tuple[int, int],
    region: str,
    overwrite: bool,
    console: Console,
) -> None:
    from benchtop_sim.render import RenderingUnavailableError  # noqa: PLC0415

    if out.exists() and not overwrite:
        _fail(f"{out} already exists.", run=f"benchtop envs view {task} --out {out} --overwrite")
    if out.suffix.lower() != ".mp4":
        _fail(f"{out} is not an .mp4 file name.", run=f"benchtop envs view {task} --out {task}.mp4")
    if not out.parent.is_dir():
        _fail(f"The folder {out.parent} does not exist.", run=f"mkdir -p {out.parent}")
    try:
        info, record = _render_with_progress(
            task, out=out, seed=seed, cameras=cameras, size=size, region=region, console=console
        )
    except RenderingUnavailableError as error:
        _fail(
            "Offscreen rendering is not available here.",
            cause=f"{error} On a machine without a display, MuJoCo needs MUJOCO_GL=egl (or osmesa).",
            run=f"MUJOCO_GL=egl benchtop envs view {task}   (then: benchtop doctor)",
        )
    except ValueError as error:
        _fail(str(error), run="benchtop envs view --help")
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    megabytes = info.size_bytes / 1e6
    console.print(
        f"[success]{glyph}[/success] Wrote [accent]{escape(str(info.path))}[/accent]  "
        f"[muted]{info.seconds:.1f} s, {info.frames} frames, {info.width}x{info.height} at {info.fps} fps, "
        f"{info.codec}, {megabytes:.1f} MB[/muted]",
        soft_wrap=True,
    )
    console.print(
        f"[muted]Seed {seed}; cameras {', '.join(cameras)} (left to right).[/muted]"
        + (" [muted]The sweep satisfied the task and stopped early.[/muted]" if record.success else ""),
        soft_wrap=True,
    )


def _render_with_progress(
    task: str,
    *,
    out: Path,
    seed: int,
    cameras: tuple[str, ...],
    size: tuple[int, int],
    region: str,
    console: Console,
) -> tuple[VideoInfo, SweepEpisode]:
    """Render the video, with a progress bar on an interactive terminal and silently elsewhere."""
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn  # noqa: PLC0415

    from benchtop_lab.envs.view import render_sweep_video  # noqa: PLC0415
    from benchtop_sim import LEROBOT_SIM  # noqa: PLC0415
    from benchtop_sim.sweep import joint_sweep  # noqa: PLC0415

    if not console.is_terminal or console.is_dumb_terminal:
        return render_sweep_video(task, out, seed=seed, cameras=cameras, size=size, region=region)
    total = len(joint_sweep(fps=int(str(LEROBOT_SIM["fps"])))) + 1
    columns = (TextColumn("Rendering"), BarColumn(), MofNCompleteColumn(), TextColumn("frames"))
    with Progress(*columns, console=console, transient=True) as progress:
        bar = progress.add_task("render", total=total)
        return render_sweep_video(
            task,
            out,
            seed=seed,
            cameras=cameras,
            size=size,
            region=region,
            on_frame=lambda: progress.advance(bar),
        )


@envs_app.command("export")
def export_task(
    task: Annotated[str, typer.Argument(help=_TASK_HELP, show_default=False)],
    out: Annotated[
        Path | None, typer.Option(help="Folder to write. Default: ./envhub/<task>", show_default=False)
    ] = None,
    overwrite: Annotated[
        bool, typer.Option(help="Replace an earlier, unmodified export in that folder.")
    ] = False,
) -> None:
    """Export a task as a self-contained LeRobot EnvHub folder (no Benchtop Lab install needed to use it)."""
    _check_task(task)
    from benchtop_sim import envhub  # noqa: PLC0415

    target = out or Path("envhub") / task
    try:
        result = envhub.export(task, target, overwrite=overwrite)
    except FileExistsError as error:
        if overwrite:  # the folder holds something other than an unmodified export: never replace it
            _fail(
                str(error),
                cause="Choose another folder.",
                run=f"benchtop envs export {task} --out envhub/{task}-2",
            )
        _fail(str(error), run=f"benchtop envs export {task} --out {target} --overwrite")
    except (NotADirectoryError, ValueError) as error:
        _fail(str(error), run=f"benchtop envs export {task} --out envhub/{task}")
    console = make_console()
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    console.print(
        f"[success]{glyph}[/success] Exported [accent]{escape(task)}[/accent] to {escape(str(result.path))}  "
        f"[muted]{len(result.files)} files, {result.total_bytes / 1e6:.1f} MB[/muted]",
        soft_wrap=True,
    )
    hub_path = target.as_posix()
    if not (target.is_absolute() or hub_path.startswith(("./", "../"))):
        hub_path = f"./{hub_path}"  # LeRobot reads a bare name as a Hub repository id
    console.print(f"[muted]Check it:[/muted] benchtop envs verify {escape(hub_path)}", soft_wrap=True)
    console.print(
        f"[muted]Use it:[/muted]   lerobot-eval --env.type=envhub --env.hub_path={escape(hub_path)} "
        "--env.trust_remote_code=true --policy.path=<checkpoint>",
        soft_wrap=True,
    )


@envs_app.command()
def verify(
    folder: Annotated[Path, typer.Argument(help="An EnvHub export folder.", show_default=False)],
) -> None:
    """Check an EnvHub export against its manifest: every file present, unchanged, and nothing added."""
    from benchtop_sim import envhub  # noqa: PLC0415

    try:
        problems = envhub.verify(folder)
    except (FileNotFoundError, NotADirectoryError, ValueError, KeyError) as error:
        _fail(
            f"{folder} is not an EnvHub export.",
            cause=f"No readable manifest: {error}",
            run="benchtop envs export reach --out envhub/reach",
        )
    console = make_console()
    unicode = console.encoding.lower().startswith("utf")
    if problems:
        glyph = STATUS_GLYPHS["error"] if unicode else "x"
        console.print(f"[error]{glyph} {escape(str(folder))} does not match its manifest:[/error]")
        for problem in problems:
            console.print(f"  {escape(problem)}", soft_wrap=True)
        console.print(
            "  [muted]Export it again:[/muted] benchtop envs export <task> --out <folder> --overwrite"
        )
        raise typer.Exit(1)
    glyph = STATUS_GLYPHS["success"] if unicode else "+"
    console.print(f"[success]{glyph}[/success] {escape(str(folder))} matches its manifest.")
