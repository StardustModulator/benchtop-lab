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
from typing import TYPE_CHECKING, Final, Literal

from benchtop_core.stats import describe_threshold, format_percent, min_successes
from benchtop_real.evaluation.files import LOG_FILE
from benchtop_real.evaluation.heatmap import HEATMAP_FILE
from benchtop_real.evaluation.protocol import CATEGORY_INFO, RESET_STEPS, ZONES

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from benchtop_real.evaluation.models import RealEvalLog

__all__ = [
    "CHECK_IDS",
    "PASS_LOWER_BOUND",
    "PASS_TRIALS",
    "BarStatus",
    "check_values",
    "headline",
    "index_ranges",
    "missing_videos",
    "pass_bar",
    "percent",
    "render_markdown",
]

PASS_LOWER_BOUND: Final = 0.40
"""P8's Pass (PLAN §5.3): the lower bound of the 95% Wilson interval of 20 real trials is at least 40%."""

PASS_TRIALS: Final = 20
"""P8's Pass is judged on (at least) 20 trials; fewer, or an unfinished run, is only provisional."""

BarStatus = Literal["met", "not_met", "provisional"]
"""Where a run stands against P8's Pass bar: `provisional` until a complete run of at least 20 trials."""

CHECK_IDS: Final[dict[str, str]] = {
    "real_trials": "Real trials run",
    "real_complete": "1 when every planned trial has been run, else 0",
    "real_successes": "Real trials that succeeded",
    "real_success_rate": "Real success rate (point estimate, 0–1)",
    "real_success_lb95": "Lower bound of the 95% Wilson interval of the real success rate (0–1)",
    "real_zones_tested": "Grid-mat zones with at least one trial (of 9)",
    "real_zones_succeeded": "Grid-mat zones with at least one success (of 9)",
    "real_videos": "Trials whose video file exists (relative paths are read from the log's folder)",
}
"""The `checks.json` values a real evaluation provides, with what each measures (for a rubric's `checks`)."""


def percent(value: float, rounding: Literal["nearest", "down", "up"] = "nearest") -> str:
    """A fraction as a whole percentage, e.g. `0.481` → `48%` (lower bounds round down, upper bounds up)."""
    return format_percent(value, rounding=rounding)


def headline(log: RealEvalLog) -> str:
    """One sentence: the count, the rate and the 95% interval (or that no trial has run)."""
    summary = log.summary
    if summary.n == 0 or summary.rate is None or summary.lb95 is None or summary.ub95 is None:
        return "No trials yet."
    planned = "" if log.complete else f"; {summary.n} of {log.protocol.trials} planned trials run so far"
    return (
        f"{summary.successes} of {summary.n} trials succeeded ({percent(summary.rate)}){planned}. With 95% "
        f"confidence the true success rate is between {percent(summary.lb95, 'down')} and "
        f"{percent(summary.ub95, 'up')}."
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


def pass_bar(log: RealEvalLog) -> tuple[BarStatus, str] | None:
    """Where the run stands against P8's Pass bar, and a short line saying so; `None` before any trial.

    The bar is `met` or `not_met` only for a complete run of at least `PASS_TRIALS` trials; before that it
    is `provisional`, however high the lower bound so far (3 successes in 3 trials have a lower bound of 43%).
    """
    summary = log.summary
    if summary.n == 0 or summary.lb95 is None:
        return None
    clears = describe_threshold(summary.successes, summary.n, PASS_LOWER_BOUND).verdict == "meets"
    sign = "≥" if clears else "<"
    line = f"lower bound {percent(summary.lb95, 'down')} {sign} {percent(PASS_LOWER_BOUND)}"
    if not log.complete or summary.n < PASS_TRIALS:
        target = max(log.protocol.trials, PASS_TRIALS)
        return "provisional", f"{line}, provisional: {summary.n} of the {target} trials P8 asks for"
    if clears:
        return "met", line
    needed = min_successes(summary.n, PASS_LOWER_BOUND)
    if needed is not None:
        line += f" (needs {needed} of {summary.n} successes)"
    return "not_met", line


def check_values(log: RealEvalLog, folder: Path) -> dict[str, float]:
    """The numbers a rubric's `check` criteria read from `checks.json` (see `CHECK_IDS`).

    A rubric should require `real_trials >= 20` and `real_complete >= 1` beside the lower bound: an
    unfinished or short run has a lower bound too. The rate and its lower bound are left out before the
    first trial.

    Args:
        log: The evaluation log.
        folder: The log's folder, which relative video paths are read from (`real_videos` counts files).
    """
    summary = log.summary
    values: dict[str, float] = {
        "real_trials": float(summary.n),
        "real_complete": 1.0 if log.complete else 0.0,
        "real_successes": float(summary.successes),
    }
    if summary.rate is not None and summary.lb95 is not None:
        values["real_success_rate"] = summary.rate
        values["real_success_lb95"] = summary.lb95
    values["real_zones_tested"] = float(sum(cell.trials > 0 for cell in summary.zone_map.values()))
    values["real_zones_succeeded"] = float(sum(cell.successes > 0 for cell in summary.zone_map.values()))
    with_video = sum(trial.video is not None for trial in log.trials)
    values["real_videos"] = float(with_video - len(missing_videos(log, folder)))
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
    bar = pass_bar(log)
    if bar is None or summary.lb95 is None:
        return []
    ask = (
        f"P8's Pass asks for a lower bound of at least {percent(PASS_LOWER_BOUND)} over a complete run of at "
        f"least {PASS_TRIALS} trials."
    )
    if bar[0] == "provisional":
        target = max(log.protocol.trials, PASS_TRIALS)
        return [
            f"{ask} *Provisional:* {summary.n} of the {target} trials are in, so the lower bound so far "
            f"({percent(summary.lb95, 'down')}) cannot pass or fail it yet.",
            "",
        ]
    verdict = describe_threshold(summary.successes, summary.n, PASS_LOWER_BOUND)
    lines = [f"{ask} {verdict.headline}"]
    needed = min_successes(summary.n, PASS_LOWER_BOUND)
    if needed is not None:
        lines.append(f"With {summary.n} trials, that takes at least {needed} successes.")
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
        ("Run", f"{log.created:%Y-%m-%d %H:%M} to {log.updated:%Y-%m-%d %H:%M} ({_offset(log.created)})"),
        ("Written by", log.generator),
    ]
    return ["| | |", "| --- | --- |", *(f"| {key} | {value} |" for key, value in rows), ""]


def _offset(moment: datetime) -> str:
    """`UTC+05:30`: the same text whether the time was just taken or read back from JSON."""
    raw = moment.strftime("%z") or "+0000"
    return f"UTC{raw[:3]}:{raw[3:5]}"


def _alt(log: RealEvalLog) -> str:
    """The heatmap's alt text: the finding, not the picture."""
    if log.summary.n == 0:
        return "Zone heatmap of the grid mat: no trials yet"
    never = [zone_id for zone_id, cell in log.summary.zone_map.items() if cell.trials and not cell.successes]
    untested = [zone_id for zone_id, cell in log.summary.zone_map.items() if not cell.trials]
    parts = [f"Success by zone of the grid mat, robot base at the bottom. {headline(log)}"]
    worst = f"No success in {', '.join(never)}." if never else "Every tested zone succeeded at least once."
    parts.append(worst)
    if untested:
        parts.append(f"Not tested: {', '.join(untested)}.")
    return " ".join(parts).replace("[", "(").replace("]", ")")


def _zones(log: RealEvalLog) -> list[str]:
    lines = [
        "## Zones",
        "",
        f"![{_alt(log)}]({HEATMAP_FILE})",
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
            target = trial.video.replace("<", "%3C").replace(">", "%3E")
            video = f"[{_cell(trial.video)}](<{target}>)"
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
        f"*Benchtop Lab real evaluation log ({_code(LOG_FILE)}, schema version {log.schema_version}).*",
        "",
    ]
    return "\n".join(lines)
