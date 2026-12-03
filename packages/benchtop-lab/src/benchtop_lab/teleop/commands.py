# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop teleop`: drive the simulated SO-101 from the keyboard (or a gamepad) and record a dataset.

The command parses options, opens the input devices and the optional viewer window, and prints; the loop is
`benchtop_lab.teleop.record`. With `--leader-port` it prints the LeRobot commands for a real leader arm
instead (`benchtop_lab.teleop.leader`). Implementations are imported when the command runs, so `benchtop
--help` stays fast.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.markup import escape

from benchtop_lab.console import make_console
from benchtop_lab.demo.commands import MIN_SIDE, _cameras, _fail, _same_command

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_lab.teleop.inputs import InputSource
    from benchtop_lab.teleop.record import TeleopResult, TeleopSettings, Viewer

__all__ = ["teleop"]


def teleop(  # noqa: PLR0917 (Typer passes CLI arguments and options as parameters)
    task: Annotated[str, typer.Argument(help="Task name, e.g. reach (see: benchtop envs list).")],
    episodes: Annotated[int, typer.Option(min=1, help="Episodes the dataset should hold.")] = 5,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Dataset folder (default: outputs/benchtop/teleop/<task>). A recording there resumes.",
            show_default=False,
        ),
    ] = None,
    cameras: Annotated[
        str, typer.Option(help="Cameras to record, comma-separated, or 'none' for a state-only dataset.")
    ] = "front,wrist",
    height: Annotated[int, typer.Option(min=MIN_SIDE, max=480, help="Image height, pixels.")] = 128,
    width: Annotated[int, typer.Option(min=MIN_SIDE, max=640, help="Image width, pixels.")] = 128,
    video: Annotated[
        bool, typer.Option("--video/--images", help="Store cameras as MP4 video (small) or PNG images.")
    ] = True,
    keep_failures: Annotated[
        bool,
        typer.Option(help="Also save episodes that ran out of time or that you ended early (Enter)."),
    ] = False,
    region: Annotated[
        str, typer.Option(help="Where episodes start: in_distribution or extrapolation.")
    ] = "in_distribution",
    first_seed: Annotated[
        int, typer.Option(min=0, help="First train seed; attempt k uses seed first+k.")
    ] = 0,
    seconds: Annotated[
        float, typer.Option(min=1.0, max=600.0, help="Time limit of one episode, seconds.")
    ] = 60.0,
    checkpoint_every: Annotated[
        int, typer.Option(min=1, help="Make the dataset durable every N episodes (a crash loses at most N).")
    ] = 5,
    repo_id: Annotated[
        str | None,
        typer.Option(
            help="LeRobot repo id stored in the dataset. Default: local/<task>-teleop.", show_default=False
        ),
    ] = None,
    input_device: Annotated[
        str,
        typer.Option(
            "--input",
            help="auto (keyboard, plus a gamepad if pygame finds one), keyboard or gamepad.",
        ),
    ] = "auto",
    viewer: Annotated[
        bool | None,
        typer.Option(
            "--viewer/--no-viewer",
            help="Open MuJoCo's viewer window. Default: when a display is available and keys come live.",
            show_default=False,
        ),
    ] = None,
    keys_from: Annotated[
        Path | None,
        typer.Option(
            help="Replay key presses from a file (one line per control step) instead of the keyboard.",
            show_default=False,
        ),
    ] = None,
    leader_port: Annotated[
        str | None,
        typer.Option(
            help="Print the LeRobot commands that drive this task with an SO-101 leader arm on this port.",
            show_default=False,
        ),
    ] = None,
    leader_id: Annotated[
        str | None,
        typer.Option(help="The leader arm's calibration id (with --leader-port).", show_default=False),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Teleoperate the simulated SO-101 with the keyboard and record a LeRobotDataset v3.

    Keys move the gripper in the robot's frame (W/S forward and back, A/D left and right, R/F up and down),
    tilt it (T/G), roll the wrist (Q/E) and open or close it (O/C). Enter starts an episode and ends it early;
    a success ends it by itself and is saved. Backspace discards the episode, Esc quits. Ctrl-C keeps the
    saved episodes; run the same command again to resume. With --leader-port, print the commands that drive
    the simulation with a real SO-101 leader arm through LeRobot instead.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_lab.teleop.record import TeleopSettings  # noqa: PLC0415
    from benchtop_sim import TASKS  # noqa: PLC0415
    from benchtop_sim.render import RenderingUnavailableError  # noqa: PLC0415

    if task not in TASKS:
        _fail(
            f"Unknown task {task!r}.",
            cause=f"Available tasks: {', '.join(sorted(TASKS))}.",
            fix="benchtop envs list",
            code=2,
        )
    if input_device not in {"auto", "keyboard", "gamepad"}:
        _fail(f"Unknown input {input_device!r}.", cause="Use auto, keyboard or gamepad.", fix="", code=2)
    settings = TeleopSettings(
        task=task,
        episodes=episodes,
        cameras=_cameras(cameras),
        image_size=(height, width),
        video=video,
        success_only=not keep_failures,
        region=region,
        first_seed=first_seed,
        episode_seconds=seconds,
        checkpoint_every=checkpoint_every,
        repo_id=repo_id or f"local/{task}-{'leader' if leader_port else 'teleop'}",
    )
    folder = f"{task}-leader" if leader_port is not None else task
    root = out if out is not None else Path("outputs") / "benchtop" / "teleop" / folder
    console = make_console()
    if leader_port is not None:
        _print_leader(settings, root, leader_port, leader_id, console, json_output=json_output)
        return
    again = _same_command(sys.argv[1:])
    try:
        result = _run(settings, root, console, input_device, viewer, keys_from, quiet=json_output)
    except KeyboardInterrupt:
        from benchtop_lab.demo.commands import _kept_after_interrupt  # noqa: PLC0415

        _fail("Interrupted.", cause=_kept_after_interrupt(root), fix=f"resume with: {again}", code=130)
    except BenchtopError as error:
        _fail(error.what, cause=error.cause, fix=error.fix)
    except RenderingUnavailableError as error:
        _fail(
            "Offscreen rendering is not available here, so the cameras cannot be recorded.",
            cause=f"{error} On a machine without a display, MuJoCo needs MUJOCO_GL=egl (or osmesa).",
            fix=f"MUJOCO_GL=egl {again}   (or --cameras none; then: benchtop doctor)",
        )
    if json_output:
        typer.echo(json.dumps(result.to_json(), indent=2))
    else:
        _print_summary(result, settings, console)
    if not result.complete:
        _fail(
            f"The dataset holds {result.saved} of {settings.episodes} episodes.",
            cause="the session ended before every episode was recorded.",
            fix=f"continue with: {again}",
        )


def _sources(
    stack: ExitStack, input_device: str, keys_from: Path | None
) -> tuple[list[InputSource], str, bool]:
    """Open the input devices: the sources, a description for the header, and whether they are live."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_lab.teleop.inputs import ScriptedKeys, TerminalKeys, open_gamepad, read_key_script  # noqa: PLC0415

    if keys_from is not None:
        script = read_key_script(keys_from)
        return [ScriptedKeys(script)], f"key script {keys_from} ({len(script):,} steps)", False
    sources: list[InputSource] = []
    described: list[str] = []
    gamepad = open_gamepad() if input_device in {"auto", "gamepad"} else None
    if gamepad is not None:
        stack.callback(gamepad.close)
        sources.append(gamepad)
        described.append(f"gamepad ({gamepad.device})")
    elif input_device == "gamepad":
        raise BenchtopError(
            "No gamepad was found.",
            cause="pygame is not installed, or no game controller is plugged in.",
            fix="pip install pygame, plug the controller in and run the command again (or --input keyboard).",
        )
    if sys.stdin.isatty() or gamepad is None:
        keys = stack.enter_context(TerminalKeys())
        sources.insert(0, keys)
        described.insert(0, "keyboard (this terminal)")
    return sources, " + ".join(described), True


def _display_available() -> bool:
    platform: str = sys.platform  # a plain string: mypy would otherwise check one platform only
    if platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


class _MujocoViewer:
    """MuJoCo's passive viewer window, synced after every control step."""

    def __init__(self, handle: Any) -> None:  # noqa: ANN401
        self._handle = handle

    def sync(self) -> bool:
        if not self._handle.is_running():
            return False
        self._handle.sync()
        return True

    def close(self) -> None:
        self._handle.close()


def _viewer_factory(console: Console) -> Any:  # noqa: ANN401
    def open_viewer(env: Any) -> Viewer | None:  # noqa: ANN401
        try:
            import mujoco.viewer  # noqa: PLC0415

            handle = mujoco.viewer.launch_passive(
                env.model, env.data, show_left_ui=False, show_right_ui=False
            )
        except Exception as exc:  # noqa: BLE001  (any failure: carry on without the window)
            console.print(
                f"  [warning]{'▲' if console.encoding.lower().startswith('utf') else '!'}[/warning] "
                f"No viewer window ({escape(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)}); "
                "recording continues. On macOS run under mjpython; elsewhere check the display, "
                "or pass --no-viewer.",
                soft_wrap=True,
            )
            return None
        return _MujocoViewer(handle)

    return open_viewer


def _run(  # noqa: PLR0917
    settings: TeleopSettings,
    root: Path,
    console: Console,
    input_device: str,
    viewer: bool | None,
    keys_from: Path | None,
    *,
    quiet: bool,
) -> TeleopResult:
    from benchtop_lab.teleop.record import RealTimeClock, record_teleop  # noqa: PLC0415
    from benchtop_lab.teleop.view import header_rows, live_panel, print_rows  # noqa: PLC0415

    with ExitStack() as stack:
        sources, described, live_keys = _sources(stack, input_device, keys_from)
        use_viewer = viewer if viewer is not None else (live_keys and _display_available())
        clock = RealTimeClock() if live_keys or use_viewer else None
        factory = _viewer_factory(console) if use_viewer else None
        if quiet:
            return record_teleop(settings, root, sources, clock=clock, viewer=factory)
        console.print(f"[accent]benchtop teleop[/accent] · {escape(settings.task)}", soft_wrap=True)
        print_rows(
            console,
            header_rows(settings, root, described + (" · viewer window" if use_viewer else ""), console),
        )
        if not (console.is_terminal and not console.is_dumb_terminal):
            return record_teleop(settings, root, sources, clock=clock, viewer=factory)
        from rich.live import Live  # noqa: PLC0415

        with Live(console=console, auto_refresh=False, transient=True) as live:
            counter = [0]

            def update(view: Any) -> None:  # noqa: ANN401
                counter[0] += 1
                if counter[0] % 3 == 0:  # 10 redraws a second at 30 fps
                    live.update(live_panel(view, settings, console), refresh=True)

            return record_teleop(settings, root, sources, clock=clock, viewer=factory, on_update=update)
    raise AssertionError  # pragma: no cover  (ExitStack does not swallow exceptions)


def _noun(saved: int, of: str) -> str:
    return "episode" if saved == 1 and not of else "episodes"


def _print_summary(result: TeleopResult, settings: TeleopSettings, console: Console) -> None:
    from benchtop_lab.demo.commands import _count, train_command  # noqa: PLC0415
    from benchtop_lab.teleop.view import glyph, print_rows, summary_rows  # noqa: PLC0415

    for summary, reason, kept in result.new_episodes:
        verdict = "saved" if kept else "left out"
        console.print(
            f"  seed {summary.seed:>6}  {reason.replace('_', ' '):<11} {summary.frames:>5} frames  {verdict}",
            soft_wrap=True,
            highlight=False,
        )
    status, fallback = ("success", "+") if result.complete else ("warning", "!")
    mark = glyph(console, status, fallback)
    of = "" if result.complete else f" of {settings.episodes:,}"
    console.print(
        f"[{status}]{mark}[/{status}] Saved {result.saved:,}{of} {_noun(result.saved, of)}"
        f" ({_count(result.frames, 'frame')}) to [accent]{escape(str(result.root))}[/accent]",
        soft_wrap=True,
    )
    print_rows(
        console,
        summary_rows(
            result,
            train_command(result, name=f"{Path(result.root).name}-teleop") if result.complete else None,
        ),
    )


def _instruction(settings: TeleopSettings) -> str:
    """The instruction of the first seed (LeRobot's recorder stores one `single_task` for every episode)."""
    from benchtop_sim import BenchtopEnv, EnvConfig, make_task  # noqa: PLC0415

    env = BenchtopEnv(make_task(settings.task), EnvConfig(cameras=(), region=settings.region))  # type: ignore[arg-type]
    try:
        env.reset(seed=settings.first_seed)
        return str(env.task_description)
    finally:
        env.close()


def _print_leader(
    settings: TeleopSettings,
    root: Path,
    port: str,
    leader_id: str | None,
    console: Console,
    *,
    json_output: bool,
) -> None:
    from benchtop_lab.teleop.leader import (  # noqa: PLC0415
        LeaderRoute,
        export_command,
        record_command,
        shell,
        teleoperate_command,
    )

    if not leader_id:
        _fail(
            "--leader-port needs --leader-id: the id the leader arm was calibrated with.",
            cause="LeRobot loads the leader's calibration file by that id.",
            fix=f"benchtop teleop {settings.task} --leader-port {port} --leader-id <id>   "
            "(calibrate first: lerobot-calibrate --teleop.type=so101_leader "
            f"--teleop.port={port} --teleop.id=<id>)",
            code=2,
        )
    route = LeaderRoute(
        task=settings.task,
        port=port,
        leader_id=leader_id,
        export_dir=Path("envhub") / settings.task,
        dataset_root=root,
        repo_id=settings.repo_id,
        instruction=_instruction(settings),
        episodes=settings.episodes,
        episode_seconds=settings.episode_seconds,
        image_size=settings.image_size,
    )
    commands = {
        "export": shell(export_command(route)),
        "teleoperate": shell(teleoperate_command(route)),
        "record": shell(record_command(route)),
    }
    if json_output:
        typer.echo(json.dumps(commands, indent=2))
        return
    console.print(f"[accent]benchtop teleop[/accent] · {escape(settings.task)} · leader arm", soft_wrap=True)
    console.print(
        "  [muted]LeRobot reads the leader and drives the simulation; nothing here moves a real arm.[/muted]",
        soft_wrap=True,
    )
    steps = (
        ("1. Export the task once", commands["export"]),
        ("2. Try it (Ctrl-C to stop)", commands["teleoperate"]),
        ("3. Record", commands["record"]),
    )
    for title, command in steps:
        console.print(f"\n  {title}", soft_wrap=True)
        console.print(f"  {escape(command)}", soft_wrap=True, highlight=False)
