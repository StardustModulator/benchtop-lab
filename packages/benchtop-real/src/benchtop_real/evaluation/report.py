# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a real evaluation for people (`real-eval.md`) and for the grader (`checks.json` values).

The Markdown report leads with the success count and its 95% Wilson interval, says plainly whether the lower
bound clears P8's Pass bar (40%: on 20 trials that takes 13 successes), then shows the zone heatmap, the zone
table, the failures by category and every trial with its video. `check_values` turns the summary into the
numbers a project rubric's `check` criteria compare (`real_success_lb95` and friends), which is how a real
evaluation reaches the grader's report card (`benchtop grade` reads them from the project's `checks.json`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.stats import describe_threshold, min_successes
from benchtop_real.evaluation.heatmap import HEATMAP_FILE
from benchtop_real.evaluation.protocol import CATEGORY_INFO, RESET_STEPS, ZONES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_real.evaluation.models import RealEvalLog

__all__ = [
    "CHECK_IDS",
    "PASS_LOWER_BOUND",
    "check_values",
    "headline",
    "index_ranges",
    "missing_videos",
    "pass_bar",
    "percent",
    "render_markdown",
]

LOG_NAME: Final = "real-eval.json"

PASS_LOWER_BOUND: Final = 0.40
"""P8's Pass (PLAN §5.3): the lower bound of the 95% Wilson interval of 20 real trials is at least 40%."""

CHECK_IDS: Final[dict[str, str]] = {
    "real_trials": "Real trials run",
    "real_successes": "Real trials that succeeded",
    "real_success_rate": "Real success rate (point estimate, 0–1)",
    "real_success_lb95": "Lower bound of the 95% Wilson interval of the real success rate (0–1)",
    "real_zones_tested": "Grid-mat zones with at least one trial (of 9)",
    "real_zones_succeeded": "Grid-mat zones with at least one success (of 9)",
    "real_videos": "Trials with a video recorded in the log",
}
"""The `checks.json` values a real evaluation provides, with what each measures (for a rubric's `checks`)."""


def percent(value: float) -> str:
    """A fraction as a whole percentage, e.g. `0.481` → `48%`."""
    return f"{value * 100:.0f}%"


def headline(log: RealEvalLog) -> str:
    """One sentence: the count, the rate and the 95% interval (or that no trial has run)."""
    summary = log.summary
    if summary.n == 0 or summary.rate is None or summary.lb95 is None or summary.ub95 is None:
        return "No trials yet."
    planned = "" if log.complete else f"; {summary.n} of {log.protocol.trials} planned trials run so far"
    return (
        f"{summary.successes} of {summary.n} trials succeeded ({percent(summary.rate)}){planned}. With 95% "
        f"confidence the true success rate is between {percent(summary.lb95)} and {percent(summary.ub95)}."
    )


def index_ranges(indices: Sequence[int]) -> str:
    """Trial numbers as short ranges: `[1, 2, 3, 5, 7, 8]` → `1–3, 5, 7–8`."""
    runs: list[list[int]] = []
    for index in sorted(set(indices)):
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return ", ".join(str(run[0]) if len(run) == 1 else f"{run[0]}–{run[-1]}" for run in runs)


def pass_bar(log: RealEvalLog) -> tuple[bool, str] | None:
    """Whether the lower bound clears P8's Pass bar, and a short line saying so; `None` before any trial."""
    summary = log.summary
    if summary.n == 0 or summary.lb95 is None:
        return None
    met = describe_threshold(summary.successes, summary.n, PASS_LOWER_BOUND).verdict == "meets"
    sign = "≥" if met else "<"
    line = f"lower bound {percent(summary.lb95)} {sign} {percent(PASS_LOWER_BOUND)}"
    needed = min_successes(log.protocol.trials, PASS_LOWER_BOUND)
    if not met and needed is not None:
        line += f" (needs {needed} of {log.protocol.trials} successes)"
    return met, line


def check_values(log: RealEvalLog) -> dict[str, float]:
    """The numbers a rubric's `check` criteria read from `checks.json` (see `CHECK_IDS`).

    The rate and its lower bound are left out before the first trial (there is nothing to measure).
    """
    summary = log.summary
    values: dict[str, float] = {
        "real_trials": float(summary.n),
        "real_successes": float(summary.successes),
    }
    if summary.rate is not None and summary.lb95 is not None:
        values["real_success_rate"] = summary.rate
        values["real_success_lb95"] = summary.lb95
    values["real_zones_tested"] = float(sum(cell.trials > 0 for cell in summary.zone_map.values()))
    values["real_zones_succeeded"] = float(sum(cell.successes > 0 for cell in summary.zone_map.values()))
    values["real_videos"] = float(sum(trial.video is not None for trial in log.trials))
    return values


def missing_videos(log: RealEvalLog, folder: Path) -> list[int]:
    """Trials whose recorded video is not a file (relative paths are read from `folder`, the log's folder)."""
    missing = []
    for trial in log.trials:
        if trial.video is None:
            continue
        path = Path(trial.video)
        if not (path if path.is_absolute() else folder / path).is_file():
            missing.append(trial.index)
    return missing


def _cell(text: str) -> str:
    """Table-safe text: pipes escaped, line breaks flattened."""
    return " ".join(text.replace("|", "\\|").split())


def _code(text: str) -> str:
    return f"`{text.replace('`', "'")}`"


def _bar(log: RealEvalLog) -> list[str]:
    summary = log.summary
    if summary.n == 0:
        return []
    verdict = describe_threshold(summary.successes, summary.n, PASS_LOWER_BOUND)
    lines = [f"P8's Pass asks for a lower bound of at least {percent(PASS_LOWER_BOUND)}. {verdict.headline}"]
    needed = min_successes(log.protocol.trials, PASS_LOWER_BOUND)
    if needed is not None:
        lines.append(
            f"With all {log.protocol.trials} planned trials, that takes at least {needed} successes."
        )
    return [" ".join(lines), ""]


def _spec(log: RealEvalLog) -> list[str]:
    robot, protocol = log.robot, log.protocol
    calibration = (
        f"{_code(robot.calibration_sha256[:16])}… (SHA-256"
        + (f"; calibration check {robot.calib_check}" if robot.calib_check else "")
        + ")"
        if robot.calibration_sha256
        else "not recorded"
    )
    rows = [
        ("Task", _cell(protocol.task)),
        ("Policy", _code(_cell(protocol.policy))),
        ("Robot", f"{robot.type} {_code(_cell(robot.id))}"),
        ("Calibration", calibration),
        ("Mat", f"{_code(protocol.mat)}, 9 zones"),
        ("Plan", f"{protocol.trials} trials, seed {protocol.seed}"),
        ("Reset", f"{_code(protocol.reset)}, time limit {protocol.time_limit:g} s"),
        ("Run", f"{log.created:%Y-%m-%d %H:%M} to {log.updated:%Y-%m-%d %H:%M} ({log.created:%Z})"),
        ("Written by", log.generator),
    ]
    return ["| | |", "| --- | --- |", *(f"| {key} | {value} |" for key, value in rows), ""]


def _zones(log: RealEvalLog) -> list[str]:
    lines = [
        "## Zones",
        "",
        f"![Success by zone of the grid mat, robot base at the bottom]({HEATMAP_FILE})",
        "",
        "Zones are seen from above with the robot's base at the bottom: row A is nearest the robot, "
        "column 1 is on its left. A zone has only a few trials, so read the zones for *where* the policy "
        "fails and the overall interval for *how often*.",
        "",
        "| Zone | Where | Trials | Successes | Rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in ZONES:
        cell = log.summary.zone_map[item.id]
        rate = "–" if cell.rate is None else percent(cell.rate)
        lines.append(f"| {item.id} | {item.name} | {cell.trials} | {cell.successes} | {rate} |")
    return [*lines, ""]


def _failures(log: RealEvalLog) -> list[str]:
    counts = log.summary.failure_categories
    if not counts:
        return []
    lines = ["## Failures", "", "| Category | Trials | When it applies |", "| --- | ---: | --- |"]
    for category, count in counts.items():
        info = CATEGORY_INFO[category]
        lines.append(f"| {info.title} ({_code(category)}) | {count} | {info.summary} |")
    return [*lines, ""]


def _trials(log: RealEvalLog, missing: Sequence[int]) -> list[str]:
    if not log.trials:
        return []
    lines = [
        "## Trials",
        "",
        "| # | Zone | Outcome | Category | Note | Video |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    for trial in log.trials:
        outcome = "✓ success" if trial.outcome == "success" else "✕ failure"
        category = CATEGORY_INFO[trial.failure_category].title if trial.failure_category else ""
        if trial.video is None:
            video = "none"
        else:
            video = f"[{_cell(trial.video)}]({trial.video.replace(' ', '%20')})"
            if trial.index in missing:
                video += " (missing)"
        lines.append(
            f"| {trial.index} | {trial.zone} | {outcome} | {category} | {_cell(trial.note)} | {video} |"
        )
    return [*lines, ""]


def _notes(log: RealEvalLog, missing: Sequence[int]) -> list[str]:
    notes = []
    if not log.complete:
        notes.append(
            f"The run is incomplete: {len(log.trials)} of {log.protocol.trials} trials. Continue it with "
            "`benchtop real eval --resume` and the same `--out`."
        )
    if missing:
        listed = index_ranges(missing)
        notes.append(
            f"No video file was found for trial{'s' if len(missing) > 1 else ''} {listed}. P8 asks for video "
            "evidence of every trial: copy the files to the paths in the log."
        )
    if log.robot.calibration_sha256 is None:
        notes.append(
            "The follower's calibration was not recorded. Pass `--calib-check` with the report of "
            "`benchtop real calib-check`, so the log shows which calibration the trials ran with."
        )
    elif log.robot.calib_check == "fail":
        notes.append(
            "The calibration check this log refers to failed: fix the calibration before trusting the result."
        )
    return ["## Notes", "", *(f"- {note}" for note in notes), ""] if notes else []


def _reset() -> list[str]:
    return [
        "## Protocol",
        "",
        "Before every trial:",
        "",
        *(f"{number}. {step}" for number, step in enumerate(RESET_STEPS, start=1)),
        "",
        "A trial succeeds only when the task's full success condition holds at the end, without anyone "
        "touching the arm or the object, within the time limit.",
        "",
    ]


def render_markdown(log: RealEvalLog, *, missing: Sequence[int] = ()) -> str:
    """Render the evaluation as Markdown (`real-eval.md`, beside `zone-heatmap.svg`).

    Args:
        log: The evaluation log.
        missing: Trials whose video file is missing (`missing_videos`), flagged in the table and the notes.

    Returns:
        The report as Markdown text.
    """
    lines = [
        f"# Real evaluation · {_cell(log.protocol.task)}",
        "",
        f"**{headline(log)}**",
        "",
        *_bar(log),
        *_spec(log),
        *_zones(log),
        *_failures(log),
        *_trials(log, missing),
        *_notes(log, missing),
        *_reset(),
        f"*Benchtop Lab real evaluation log ({_code(LOG_NAME)}, schema version {log.schema_version}).*",
        "",
    ]
    return "\n".join(lines)
