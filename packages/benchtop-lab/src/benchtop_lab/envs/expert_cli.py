# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop envs expert-report`: how well a task's scripted expert does, which seeds fail, and videos.

`benchtop_lab.envs.commands` registers `expert_report` on the `envs` app. The work is in `expert_run`
(episodes, videos), `expert_report` (the data and its summary) and `expert_present` (printing).
"""

from __future__ import annotations

import json
import shlex
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from benchtop_lab.completion import complete_region, complete_task
from benchtop_lab.errors import ISSUES_URL, fail

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from rich.console import Console

    from benchtop_lab.envs.expert_report import ExpertReport
    from benchtop_lab.envs.expert_run import EpisodeVideo

__all__ = ["expert_report"]

_VIDEO_SIZE = (240, 320)
_CAMERAS = ("front", "wrist")


def expert_report(  # noqa: PLR0917 (Typer passes CLI arguments and options as parameters)
    task: Annotated[
        str,
        typer.Argument(
            autocompletion=complete_task, help="Task name, e.g. obstacle_place (see: benchtop envs list)."
        ),
    ],
    episodes: Annotated[int, typer.Option(min=1, max=100_000, help="How many episodes to run.")] = 200,
    seed: Annotated[int, typer.Option(min=0, help="First episode seed; the run uses seed, seed+1, ...")] = 0,
    region: Annotated[
        str,
        typer.Option(
            autocompletion=complete_region, help="Where episodes start: in_distribution or extrapolation."
        ),
    ] = "in_distribution",
    videos: Annotated[
        Path | None,
        typer.Option(
            help="Folder for MP4 replays of the failed seeds and of one success per route, and report.json.",
            show_default=False,
        ),
    ] = None,
    max_videos: Annotated[
        int, typer.Option(min=0, max=100, help="At most this many failed seeds get a video.")
    ] = 5,
    json_output: Annotated[bool, typer.Option("--json", help="Print the report as JSON instead.")] = False,
) -> None:
    """Run a task's scripted expert on a run of seeds: success rate, failed seeds, stages, routes, videos.

    The report is what a demonstration dataset depends on: the success rate with its 95% interval, how far
    every episode got, how the metrics are spread and every failed seed with the reason. For obstacle_place
    it also checks the route balance (left within 45-55% of the routes taken) and that every episode took
    the route the expert drew. With --videos it replays chosen seeds with cameras on and writes MP4 files.
    """
    from benchtop_lab.console import make_console  # noqa: PLC0415
    from benchtop_lab.envs.commands import _check_task  # noqa: PLC0415 (commands registers this)
    from benchtop_lab.envs.expert_present import print_expert_report  # noqa: PLC0415
    from benchtop_lab.envs.expert_run import record_videos, run_expert_report, video_seeds  # noqa: PLC0415
    from benchtop_sim.experts import EXPERT_TASKS, ExpertError  # noqa: PLC0415
    from benchtop_sim.regions import REGIONS  # noqa: PLC0415
    from benchtop_sim.render import RenderingUnavailableError  # noqa: PLC0415
    from benchtop_sim.rng import MAX_SEED  # noqa: PLC0415

    _check_task(task)
    if task not in EXPERT_TASKS:
        fail(
            f"There is no scripted expert for {task!r}.",
            cause=f"Only some tasks have a scripted expert so far: {', '.join(EXPERT_TASKS)}.",
            fix="benchtop envs expert-report reach",
            code=2,
        )
    if region not in REGIONS:
        fail(
            f"Unknown --region {region!r}.",
            cause=f"Episodes start in one of two regions: {' or '.join(REGIONS)}.",
            fix=f"benchtop envs expert-report {task} --region {REGIONS[0]}",
            code=2,
        )
    if seed + episodes - 1 > MAX_SEED:
        fail(
            f"Seeds {seed}\N{EN DASH}{seed + episodes - 1} run past the largest episode seed, {MAX_SEED}.",
            cause="Episode seeds are 0 to 2**63 - 1, and the run uses --seed, --seed + 1, ...",
            fix=f"benchtop envs expert-report {task} --seed 0 --episodes {episodes}",
            code=2,
        )
    _check_video_folder(videos, task)
    console = make_console()
    command = _command(task, episodes=episodes, seed=seed, region=region, videos=videos)
    try:
        with _progress(console, "Episodes", episodes, quiet=json_output) as advance:
            report = run_expert_report(
                task, episodes=episodes, seed=seed, region=region, on_episode=lambda _: advance()
            )
    except ExpertError as error:
        fail(
            f"The scripted expert for {task} stopped: {error}",
            cause="The expert could not plan an episode: a bug in Benchtop Lab, not in your setup.",
            fix=f"report it at {ISSUES_URL} with this command: {command}",
        )
    written: list[EpisodeVideo] = []
    if videos is not None:
        chosen = video_seeds(report, max_failures=max_videos)
        try:
            videos.mkdir(exist_ok=True)
            with _progress(console, "Videos", len(chosen), quiet=json_output) as advance:
                written = record_videos(
                    report, chosen, videos, cameras=_CAMERAS, size=_VIDEO_SIZE, on_video=lambda _: advance()
                )
            data = _json(report, written)
            (videos / "report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        except RenderingUnavailableError as error:
            fail(
                "Offscreen rendering is not available here, so no video was written.",
                cause=f"{error} On a machine without a display, MuJoCo needs MUJOCO_GL=egl (or osmesa).",
                fix=f"MUJOCO_GL=egl {command}",
            )
        except OSError as error:
            fail(
                f"Could not write the videos or report.json to {videos}.",
                cause=f"{error.strerror or error}: the folder may be read-only, or the disk full.",
                fix=_command(
                    task, episodes=episodes, seed=seed, region=region, videos=Path(f"{task}-expert")
                ),
            )
    if json_output:
        typer.echo(json.dumps(_json(report, written), indent=2))
        return
    print_expert_report(report, console, videos=written, command=command)


def _check_video_folder(videos: Path | None, task: str) -> None:
    """Refuse a `--videos` path that is a file or whose parent is missing, before any episode runs.

    The folder itself is created only once the episodes are done, so a failed run leaves nothing behind.
    """
    if videos is None:
        return
    if videos.exists() and not videos.is_dir():
        fail(
            f"{videos} is a file.",
            cause="--videos takes a folder.",
            fix=f"benchtop envs expert-report {task} --videos {task}-expert",
        )
    if not videos.parent.is_dir():
        fail(
            f"The folder {videos.parent} does not exist.",
            cause="--videos creates its own folder, but not the folders above it.",
            fix=f"mkdir -p {shlex.quote(str(videos.parent))}",
        )


def _command(task: str, *, episodes: int, seed: int, region: str, videos: Path | None) -> str:
    """The command line that reproduces this run."""
    parts = ["benchtop", "envs", "expert-report", task, "--episodes", str(episodes), "--seed", str(seed)]
    if region != "in_distribution":
        parts += ["--region", region]
    if videos is not None:
        parts += ["--videos", str(videos)]
    return shlex.join(parts)


def _json(report: ExpertReport, videos: Sequence[EpisodeVideo]) -> dict[str, Any]:
    data = report.to_json()
    data["videos"] = [
        {"seed": video.seed, "path": str(video.path), "matches_report": video.matches} for video in videos
    ]
    return data


@contextmanager
def _progress(console: Console, label: str, total: int, *, quiet: bool) -> Iterator[Callable[[], None]]:
    """Yield a function that advances a progress bar: shown on a terminal, silent on pipes, files and JSON."""
    if quiet or total == 0 or not console.is_terminal or console.is_dumb_terminal:
        yield lambda: None
        return
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn  # noqa: PLC0415

    with Progress(
        TextColumn(label), BarColumn(), MofNCompleteColumn(), console=console, transient=True
    ) as bar:
        handle = bar.add_task(label, total=total)
        yield lambda: bar.advance(handle)
