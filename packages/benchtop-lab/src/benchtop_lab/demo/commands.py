# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop demo`: record scripted-expert demonstrations as a LeRobotDataset v3.

The command parses options and prints; `benchtop_lab.demo.record` runs the loop. Implementations are imported
when the command runs, so `benchtop --help` stays fast.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Protocol

import typer
from rich.markup import escape

from benchtop_lab.completion import complete_camera_list, complete_region, complete_task
from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.errors import fail

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_lab.demo.record import DemoResult, DemoSettings
    from benchtop_sim.demo import EpisodeSummary

__all__ = ["RecordedDataset", "demo", "train_command"]

MIN_SIDE = 32
"""Smallest camera side: LeRobot's AV1 encoder crashes on tiny frames (24 px does, 32 px works)."""
_SHOWN_SEEDS = 8
"""Most seeds listed in one line of the summary."""
_HUB_FLAG = "--policy.push_to_hub=false"
"""lerobot-train uploads the policy unless told not to; Benchtop Lab never publishes for the learner."""


def _glyph(console: Console, status: str, fallback: str) -> str:
    return STATUS_GLYPHS[status] if console.encoding.lower().startswith("utf") else fallback


class RecordedDataset(Protocol):
    """A recorded dataset: its folder and `repo_id` (a `DemoResult` or a `TeleopResult`)."""

    @property
    def root(self) -> Path:
        """The dataset folder."""
        ...

    @property
    def repo_id(self) -> str:
        """The dataset's LeRobot `repo_id`."""
        ...


def train_command(result: RecordedDataset, *, name: str | None = None) -> str:
    """A `lerobot-train` command line (ACT on the CPU) for a recorded dataset.

    Args:
        result: The dataset.
        name: Names the output folder `outputs/train/<name>-act`; default: the dataset folder's name.
    """
    return shlex.join(
        [
            "lerobot-train",
            "--policy.type=act",
            "--policy.device=cpu",
            _HUB_FLAG,
            f"--dataset.repo_id={result.repo_id}",
            f"--dataset.root={result.root}",
            f"--output_dir=outputs/train/{name or Path(result.root).name}-act",
        ]
    )


def _same_command(argv: list[str]) -> str:
    return shlex.join(["benchtop", *argv]) if argv else "the same benchtop demo command"


def check_region(region: str, command: str) -> None:
    """Refuse an unknown `--region` before anything is printed or recorded (exit status 2)."""
    from benchtop_sim.regions import REGIONS  # noqa: PLC0415

    if region not in REGIONS:
        fail(
            f"Unknown --region {region!r}.",
            cause=f"Episodes start in one of two regions: {' or '.join(REGIONS)}.",
            fix=f"{command} --region {REGIONS[0]}",
            code=2,
        )


def _cameras(value: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if names in {(), ("none",)}:
        return ()
    return names


def demo(  # noqa: PLR0917 (Typer passes CLI arguments and options as parameters)
    task: Annotated[
        str,
        typer.Argument(
            autocompletion=complete_task, help="Task name, e.g. pick_lift (see: benchtop envs list)."
        ),
    ],
    episodes: Annotated[int, typer.Option(min=1, help="Episodes the dataset should hold.")] = 50,
    out: Annotated[
        Path | None,
        typer.Option(
            help="Dataset folder (default: outputs/benchtop/demos/<task>). A recording there resumes.",
            show_default=False,
        ),
    ] = None,
    cameras: Annotated[
        str,
        typer.Option(
            autocompletion=complete_camera_list,
            help="Cameras to record, comma-separated, or 'none' for a state-only dataset.",
        ),
    ] = "front,wrist",
    height: Annotated[int, typer.Option(min=MIN_SIDE, max=480, help="Image height, pixels.")] = 128,
    width: Annotated[int, typer.Option(min=MIN_SIDE, max=640, help="Image width, pixels.")] = 128,
    video: Annotated[
        bool, typer.Option("--video/--images", help="Store cameras as MP4 video (small) or PNG images.")
    ] = True,
    keep_failures: Annotated[
        bool,
        typer.Option(help="Also save episodes that ran out of time (by default only successes are saved)."),
    ] = False,
    region: Annotated[
        str,
        typer.Option(
            autocompletion=complete_region, help="Where episodes start: in_distribution or extrapolation."
        ),
    ] = "in_distribution",
    first_seed: Annotated[
        int, typer.Option(min=0, help="First train seed; episode k uses seed first+k.")
    ] = 0,
    max_attempts: Annotated[
        int | None,
        typer.Option(
            min=1, help="Most seeds to try in total. Default: 2 x episodes + 10.", show_default=False
        ),
    ] = None,
    checkpoint_every: Annotated[
        int, typer.Option(min=1, help="Make the dataset durable every N episodes (a crash loses at most N).")
    ] = 10,
    repo_id: Annotated[
        str | None,
        typer.Option(
            help="LeRobot repo id stored in the dataset. Default: local/<task>-demo.", show_default=False
        ),
    ] = None,
    noise: Annotated[
        float,
        typer.Option(
            min=0.0,
            max=10.0,
            help="Disturb the executed arm targets by this many degrees (standard deviation, DART-style); "
            "the dataset keeps the expert's clean targets, so it shows how to recover. 0 turns it off.",
        ),
    ] = 0.0,
    noise_correlation: Annotated[
        float,
        typer.Option(
            min=0.0,
            max=0.99,
            help="Step-to-step correlation of the disturbance (0 is white noise); used only with --noise.",
        ),
    ] = 0.9,
    json_output: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Record scripted-expert demonstrations of a task as a LeRobotDataset v3.

    Each episode stores the joints, the object poses, the camera images, the expert's actions and the task
    instruction, and the recording log keeps every episode's seed, initial object poses and route. Ctrl-C
    keeps the saved episodes; run the same command again to resume.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_lab.demo.record import DemoSettings  # noqa: PLC0415
    from benchtop_sim import TASKS  # noqa: PLC0415
    from benchtop_sim.render import RenderingUnavailableError  # noqa: PLC0415

    if task not in TASKS:
        fail(
            f"Unknown task {task!r}.",
            cause=f"The name is misspelled or not a task in this version. Available tasks: "
            f"{', '.join(sorted(TASKS))}.",
            fix="benchtop envs list",
            code=2,
        )
    check_region(region, f"benchtop demo {task}")
    settings = DemoSettings(
        task=task,
        episodes=episodes,
        cameras=_cameras(cameras),
        image_size=(height, width),
        video=video,
        success_only=not keep_failures,
        region=region,
        first_seed=first_seed,
        max_attempts=max_attempts,
        checkpoint_every=checkpoint_every,
        repo_id=repo_id or f"local/{task}-demo",
        noise_deg=noise,
        noise_correlation=noise_correlation,
    )
    root = out if out is not None else Path("outputs") / "benchtop" / "demos" / task
    console = make_console()
    again = _same_command(sys.argv[1:])
    try:
        result = _run(settings, root, console, quiet=json_output)
    except KeyboardInterrupt:
        fail(
            "Interrupted.",
            cause=_kept_after_interrupt(root),
            fix=f"resume with: {again}",
            code=130,
        )
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix)
    except RenderingUnavailableError as error:
        fail(
            "Offscreen rendering is not available here, so the cameras cannot be recorded.",
            cause=f"{error} On a machine without a display, MuJoCo needs MUJOCO_GL=egl (or osmesa).",
            fix=f"MUJOCO_GL=egl {again}   (or --cameras none; then: benchtop doctor)",
        )
    if json_output:
        typer.echo(json.dumps(result.to_json(), indent=2))
    else:
        _print_summary(result, settings, console)
    if not result.complete:
        fail(
            f"Only {result.saved} of {_count(settings.episodes, 'episode')} were saved after "
            f"{_count(result.tried, 'seed')}.",
            cause="the expert failed on too many seeds of this task and region.",
            fix=f"rerun with --max-attempts {2 * settings.attempts_cap}"
            + (
                ""
                if settings.region == "in_distribution"
                else ", or use the default region (in_distribution)"
            )
            + ".",
        )


def _run(settings: DemoSettings, root: Path, console: Console, *, quiet: bool) -> DemoResult:
    """Record, with a header and a progress bar on an interactive terminal and plain lines elsewhere."""
    from benchtop_lab.demo.record import record_demos  # noqa: PLC0415

    if quiet:
        return record_demos(settings, root)
    _print_header(settings, root, console)
    live = console.is_terminal and not console.is_dumb_terminal
    if not live:
        return record_demos(
            settings,
            root,
            on_start=lambda r: _print_resume(r, console),
            on_episode=lambda s, r: _print_episode(s, r, settings, console),
        )
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn  # noqa: PLC0415

    columns = (
        TextColumn("Recording"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("episodes"),
        TextColumn("[muted]{task.fields[note]}[/muted]"),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=console, transient=True) as progress:
        bar = progress.add_task("demo", total=settings.episodes, note="")

        def started(result: DemoResult) -> None:
            _print_resume(result, console)
            progress.update(bar, completed=result.saved)

        def finished(summary: EpisodeSummary, result: DemoResult) -> None:
            left_out = result.tried - result.saved
            note = f"seed {summary.seed} {summary.outcome.replace('_', ' ')}"
            progress.update(bar, completed=result.saved, note=f"{note} · {left_out} left out")

        return record_demos(settings, root, on_start=started, on_episode=finished)


def _kept_after_interrupt(root: Path) -> str:
    """What survived Ctrl-C, read back from the recording log (the durable state on disk)."""
    from benchtop_core.compat import DatasetRecorder  # noqa: PLC0415
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415

    try:
        saved = len(DatasetRecorder.read_log(root).episodes)
    except BenchtopError:
        return "No episode was saved yet."
    return (
        f"The dataset keeps {_count(saved, 'saved episode')}; an episode being recorded or written when you "
        "pressed Ctrl-C is dropped, and the next run continues from there."
    )


def _print_rows(console: Console, rows: list[tuple[str, str]]) -> None:
    """Spec rows: a muted label column, then the value on one line (long commands stay copy-pasteable)."""
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        console.print(f"  [muted]{label:<{width}}[/muted]  {value}", soft_wrap=True, highlight=False)


def _print_header(settings: DemoSettings, root: Path, console: Console) -> None:
    height, width = settings.image_size
    storage = "MP4 video" if settings.video else "PNG images"
    cameras = (
        f"{', '.join(settings.cameras)} · {height}×{width} px (height × width) · {storage}"
        if settings.cameras
        else "none (state-only dataset)"
    )
    kept = "successful episodes only" if settings.success_only else "successes and time-outs"
    last = settings.first_seed + settings.attempts_cap - 1
    console.print(f"[accent]benchtop demo[/accent] · {escape(settings.task)}", soft_wrap=True)
    _print_rows(
        console,
        [
            ("Dataset", f"{escape(str(root))} [muted]({escape(settings.repo_id)})[/muted]"),
            ("Episodes", f"{settings.episodes:,} · {kept}"),
            (
                "Seeds",
                f"train {settings.first_seed:,}–{last:,}, at most {settings.attempts_cap:,} tried",
            ),
            ("Cameras", escape(cameras)),
            ("Region", escape(settings.region)),
        ],
    )


def _print_resume(result: DemoResult, console: Console) -> None:
    if result.tried:
        console.print(
            f"  [muted]Resuming: {_count(result.saved, 'episode')} saved, {_count(result.tried, 'seed')} "
            "tried.[/muted]",
            soft_wrap=True,
        )


def _print_episode(
    summary: EpisodeSummary, result: DemoResult, settings: DemoSettings, console: Console
) -> None:
    """One plain line per episode (non-interactive output, e.g. CI logs)."""
    from benchtop_lab.demo.record import keeps  # noqa: PLC0415

    status = summary.outcome.replace("_", " ")
    saved = "saved" if keeps(summary, settings) else "left out"
    console.print(
        f"  seed {summary.seed:>6}  {status:<12} {summary.frames:>4} frames  {saved}"
        f"  [muted]{result.saved}/{settings.episodes}[/muted]",
        soft_wrap=True,
        highlight=False,
    )


def _count(number: int, noun: str) -> str:
    """`1 episode`, `2 episodes`, `1,204 frames`."""
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _seeds(seeds: list[int], prefix: str = "") -> str:
    if not seeds:
        return ""
    more = ", …" if len(seeds) > _SHOWN_SEEDS else ""
    shown = ", ".join(str(seed) for seed in seeds[:_SHOWN_SEEDS]) + more
    return f" ({prefix}seeds {shown})"


def _print_summary(result: DemoResult, settings: DemoSettings, console: Console) -> None:
    if result.complete:
        glyph = _glyph(console, "success", "+")
        headline = (
            f"[success]{glyph}[/success] Saved {_count(result.saved, 'episode')} "
            f"({_count(result.frames, 'frame')})"
        )
    else:
        glyph = _glyph(console, "warning", "!")
        headline = (
            f"[warning]{glyph}[/warning] Saved {result.saved:,} of {_count(settings.episodes, 'episode')} "
            f"({_count(result.frames, 'frame')})"
        )
    console.print(f"{headline} to [accent]{escape(str(result.root))}[/accent]", soft_wrap=True)
    failed_seeds = [s.seed for s in result.new_summaries if s.outcome == "failure" and settings.success_only]
    left_out = f"{result.failed:,} timed out{_seeds(failed_seeds, 'this run: ')}"
    left_out += f" · {_count(len(result.expert_errors), 'expert error')}{_seeds(result.expert_errors)}"
    rows = [
        ("Seeds tried", f"{result.tried:,}"),
        ("Successful", f"{result.successes:,} of the saved episodes"),
    ]
    rows.append(("Left out", left_out))
    if result.routes:
        rows.append(
            ("Routes", " · ".join(f"{name} {count:,}" for name, count in sorted(result.routes.items())))
        )
    if result.complete:
        rows.append(("Train", escape(train_command(result))))
    _print_rows(console, rows)
