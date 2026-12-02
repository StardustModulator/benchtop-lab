# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Print an `ExpertReport` for `benchtop envs expert-report`.

The layout reads top to bottom like a lab notebook entry: what ran (spec rows), the headline success rate
with its interval, how far episodes got (stage funnel), the routes for `obstacle_place`, how the metrics
are spread, every failed seed with a one-line reason, and the videos. Status is never colour-only: each
verdict line starts with a glyph and says its result in words.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from benchtop_lab.console import STATUS_GLYPHS
from benchtop_lab.envs.present import NARROW_COLUMNS, _heading, _Look

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_lab.envs.expert_report import ExpertEpisode, ExpertReport, MetricSpread
    from benchtop_lab.envs.expert_run import EpisodeVideo

__all__ = ["BALANCE_BAND", "BALANCE_EPISODES", "failure_reason", "print_expert_report", "route_balance"]

BALANCE_BAND: Final[tuple[float, float]] = (0.45, 0.55)
"""The share of `left` among the routes taken that counts as balanced (MILESTONES S20)."""

BALANCE_EPISODES: Final = 200
"""Episodes around the wall the balance verdict needs (MILESTONES S20); fewer get a neutral note."""

_COUNTS: Final = frozenset({"drops", "collisions_with_obstacle", "wrong_object"})
"""Metrics that count events: printed as whole numbers."""

_UNITS: Final = {
    **dict.fromkeys(_COUNTS, "count"),
    "joint_jerk": "\N{DEGREE SIGN}/s\N{SUPERSCRIPT THREE}",
    "max_contact_force": "N",
}
"""Units of the metrics whose names do not end in one."""

_LARGE: Final = 100.0
"""From this size on a metric is printed with one decimal (jerk in degrees per second cubed, forces)."""

_ASCII_GLYPHS: Final = {"success": "+", "warning": "!", "error": "x", "info": "-"}


def route_balance(routes: dict[str, int] | None) -> float | None:
    """The share of `left` among episodes that went around the wall, or `None` when none did."""
    if not routes:
        return None
    around = routes.get("left", 0) + routes.get("right", 0)
    return routes.get("left", 0) / around if around else None


def failure_reason(episode: ExpertEpisode) -> str:
    """One line on why an episode did not succeed, from its outcome, stage and metrics."""
    if episode.outcome == "expert_error":
        first = (episode.error or "the expert raised an error").split(". ")[0].rstrip(".")
        return f"expert could not plan: {first}"
    reached = f"after {episode.stage}" if episode.stage else "before the first stage"
    parts = [f"time ran out {reached}"]
    metrics = episode.metrics
    if metrics.get("drops", 0) > 0:
        parts.append(f"dropped the object {int(metrics['drops'])}\N{MULTIPLICATION SIGN}")
    if metrics.get("collisions_with_obstacle", 0) > 0:
        parts.append(f"touched the wall in {int(metrics['collisions_with_obstacle'])} steps")
    if episode.planned_route and episode.route != episode.planned_route:
        parts.append(f"drew {episode.planned_route}, took {episode.route or 'none'}")
    return "; ".join(parts)


def _glyph(look: _Look, status: str) -> str:
    return STATUS_GLYPHS[status] if look.unicode else _ASCII_GLYPHS[status]


def _unit(name: str) -> str:
    """The unit of a metric, from its name (the tasks' `metric_help` convention)."""
    if name in _UNITS:
        return _UNITS[name]
    for suffix, unit in (("_m", "m"), ("_s", "s"), ("_rad", "rad"), ("_deg", "\N{DEGREE SIGN}")):
        if name.endswith(suffix):
            return unit
    return ""


def _digits(name: str, largest: float) -> int:
    """Decimals for a metric column: none for counts, one for large values, else three."""
    if name in _COUNTS:
        return 0
    return 1 if abs(largest) >= _LARGE else 3


def _seeds(seeds: Sequence[int]) -> str:
    if not seeds:
        return "none"
    first, last = seeds[0], seeds[-1]
    if list(seeds) == list(range(first, last + 1)):
        return f"{first}" if first == last else f"{first}\N{EN DASH}{last}"
    return ", ".join(map(str, seeds))


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "\N{EM DASH}"


def print_expert_report(
    report: ExpertReport, console: Console, *, videos: Sequence[EpisodeVideo] = (), command: str = ""
) -> None:
    """Print the report (see the module docstring).

    Args:
        report: What the expert did.
        console: Where to print; `make_console()` honours `NO_COLOR` and the terminal width.
        videos: Videos written for this report, if any.
        command: The command that reproduces the run, shown at the end.
    """
    from benchtop_core.stats.interpret import describe_success  # noqa: PLC0415

    look = _Look(console)
    trials = len(report.episodes)
    title = Text("Expert report", style="accent")
    title.append(f"  {report.task}", style="bold")
    console.print(title)
    spec = Table(box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0))
    spec.add_column(style="muted", no_wrap=True)
    spec.add_column(overflow="fold")
    limit = f"{report.episode_length} steps ({report.episode_length / report.fps:g} s at {report.fps} fps)"
    for label, value in (
        ("Region", report.region),
        ("Seeds", f"{_seeds(report.seeds)} ({trials} episode{'s' * (trials != 1)})"),
        ("Time limit", limit),
    ):
        spec.add_row(label, Text(look(value)))
    console.print(Padding(spec, (0, 0, 0, 2), expand=False))
    console.print()
    verdict = describe_success(report.successes, trials)
    status = "success" if report.successes == trials else "warning"
    line = Text(f"{_glyph(look, status)} ", style=status)
    line.append(look(verdict.headline), style="accent")
    if verdict.details:
        line.append(f" {look(verdict.details[0])}")
    console.print(line)
    _funnel(report, console, look)
    _routes(report, console, look)
    _metrics(report, console, look)
    _failures(report, console, look)
    if videos:
        _videos(videos, console, look)
    if command:
        console.print()
        again = Text("Run again: ", style="muted")
        again.append(look(command))
        console.print(again, soft_wrap=True)


def _funnel(report: ExpertReport, console: Console, look: _Look) -> None:
    _heading(console, "Stages", "how far the episodes got")
    table = look.table(("Stage", False), ("Reached", True), ("Share", True))
    trials = len(report.episodes)
    for stage, count in report.funnel():
        table.add_row(stage, str(count), look(_percent(count, trials)))
    table.columns[0].min_width = max((len(stage) for stage in report.stages), default=5)
    console.print(Padding(table, (0, 0, 0, 2), expand=False))


def _routes(report: ExpertReport, console: Console, look: _Look) -> None:
    taken = report.routes()
    if taken is None:
        return
    drawn = report.planned_routes()
    _heading(console, "Routes", "which way the cube went around the wall")
    table = look.table(("Route", False), ("Drawn", True), ("Taken", True), ("Share", True))
    total = sum(taken.values())
    for name in ("left", "right", "none"):
        planned = "\N{EM DASH}" if drawn is None or name == "none" else str(drawn[name])
        table.add_row(name, look(planned), str(taken[name]), look(_percent(taken[name], total)))
    console.print(Padding(table, (0, 0, 0, 2), expand=False))
    share = route_balance(taken)
    around = taken["left"] + taken["right"]
    low, high = BALANCE_BAND
    band = f"{100 * low:.0f}\N{EN DASH}{100 * high:.0f}%"
    observed = f"left is {share:.0%} of the {around} routes taken" if share is not None else ""
    if share is None:
        message, status = "No episode went around the wall.", "warning"
    elif around < BALANCE_EPISODES:
        message = (
            f"Too few episodes to judge the balance: {observed} (target {band} over {BALANCE_EPISODES})."
        )
        status = "info"
    elif low <= share <= high:
        message, status = f"Balanced: {observed} (target {band}).", "success"
    else:
        message, status = f"Unbalanced: {observed} (target {band}).", "warning"
    off = report.off_route()
    if drawn is not None:
        message += (
            " Every episode took the route it drew."
            if not off
            else f" {len(off)} took another route than drawn (seeds {_seeds([e.seed for e in off])})."
        )
    line = Text(f"{_glyph(look, status)} ", style="muted" if status == "info" else status)
    line.append(look(message))
    console.print(Padding(line, (0, 0, 0, 2), expand=False))


def _metrics(report: ExpertReport, console: Console, look: _Look) -> None:
    spreads = report.spreads()
    if not spreads:
        return
    _heading(console, "Metrics", 'over every episode; names as in info["metrics"]')
    if console.width < NARROW_COLUMNS:
        _narrow_metrics(spreads, console, look)
        return
    table = look.table(
        ("Metric", False), ("Unit", False), ("Median", True), ("90th pct", True), ("Max", True)
    )
    for column in table.columns[2:]:
        column.no_wrap = True
    for spread in spreads:
        digits = _digits(spread.name, spread.maximum)
        cells = (look.number(value, digits) for value in (spread.median, spread.p90, spread.maximum))
        table.add_row(spread.name, look(_unit(spread.name)), *cells)
    table.columns[0].min_width = max(len(spread.name) for spread in spreads)
    console.print(Padding(table, (0, 0, 0, 2), expand=False))


def _narrow_metrics(spreads: Sequence[MetricSpread], console: Console, look: _Look) -> None:
    """One block per metric: the name (and unit) on a line, then its three labelled numbers.

    The numbers share one line when it fits and get a line each when it does not, so a number is never
    cropped or split, however narrow the terminal.
    """
    for spread in spreads:
        digits = _digits(spread.name, spread.maximum)
        unit = _unit(spread.name)
        name = Text(spread.name)
        if unit:
            name.append(f" ({look(unit)})", style="muted")
        console.print(Padding(name, (0, 0, 0, 2), expand=False))
        pairs = []
        for label, value in (("median", spread.median), ("p90", spread.p90), ("max", spread.maximum)):
            pair = Text(f"{label} ", style="muted")
            pair.append(look.number(value, digits))
            pairs.append(pair)
        joined = Text("   ").join(pairs)
        for line in [joined] if joined.cell_len + 4 <= console.width else pairs:
            console.print(Padding(line, (0, 0, 0, 4), expand=False))


def _failures(report: ExpertReport, console: Console, look: _Look) -> None:
    failures = report.failures
    _heading(console, "Failures", f"{len(failures)} of {len(report.episodes)}" if failures else "")
    if not failures:
        line = Text(f"{_glyph(look, 'success')} ", style="success")
        line.append("No failed seeds.")
        console.print(Padding(line, (0, 0, 0, 2), expand=False))
        return
    narrow = console.width < NARROW_COLUMNS
    if narrow:
        table = look.table(("Seed", True), ("Why", False))
        for episode in failures:
            table.add_row(str(episode.seed), Text(look(failure_reason(episode))))
    else:
        table = look.table(("Seed", True), ("Outcome", False), ("Stage", False), ("Why", False))
        for episode in failures:
            outcome = episode.outcome.replace("_", " ")
            table.add_row(
                str(episode.seed), outcome, episode.stage or "none", Text(look(failure_reason(episode)))
            )
    console.print(Padding(table, (0, 0, 0, 2), expand=False))


def _videos(videos: Sequence[EpisodeVideo], console: Console, look: _Look) -> None:
    _heading(console, "Videos", "cameras left to right: front, wrist")
    for video in videos:
        status = "info" if video.matches else "warning"
        line = Text(f"{_glyph(look, status)} ", style="muted" if video.matches else status)
        line.append(str(video.path), style="accent")
        line.append(f"  seed {video.seed}, {video.episode.outcome.replace('_', ' ')}", style="muted")
        line.append(f", {video.info.seconds:.1f} s", style="muted")
        if not video.matches:
            line.append(" (the replay ended differently from the report's run)", style="warning")
        console.print(Padding(line, (0, 0, 0, 2), expand=False))
