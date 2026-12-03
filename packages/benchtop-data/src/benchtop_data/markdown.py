# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor report as Markdown (`doctor-report.md`): what was examined, the score, the checks, the findings.

A pure function of a `DoctorReport`, so the Markdown always says what the JSON says. Statuses carry a word
as well as a glyph (never colour alone), numbers are right-aligned, and each finding links to its check's
section of the documentation.
"""

from typing import Final

from benchtop_data.models import CheckOutcome, DoctorReport, Finding
from benchtop_data.scoring import CheckStatus, Severity

__all__ = ["episode_list", "points_lost", "render_markdown", "verdict"]

_STATUS: Final = {
    CheckStatus.PASSED: "✓ passed",
    CheckStatus.WARNED: "▲ warned",
    CheckStatus.FAILED: "✕ failed",
    CheckStatus.SKIPPED: "– skipped",
}
_SHORTEST_RUN: Final = 2
"""Runs longer than this are shortened to `first–last`."""
_SEVERITY: Final = {Severity.ERROR: "✕ error", Severity.WARNING: "▲ warning", Severity.INFO: "• info"}


def points_lost(report: DoctorReport) -> dict[str, float]:
    """Check id → points of the 100 it cost (its share of the score times its penalty; 0 when skipped).

    The points add up to `100 − score` before rounding down and before an error caps the score at 50.
    """
    ran = [c for c in report.checks if c.status is not CheckStatus.SKIPPED]
    total = sum(c.weight for c in ran)
    return {c.check_id: (100.0 * c.weight * c.penalty / total if c in ran else 0.0) for c in report.checks}


def verdict(report: DoctorReport) -> str:
    """One sentence: the score and how many findings of each severity."""
    if report.score is None:
        return "No check ran, so there is no score."
    counts = report.counts()
    parts = [f"{counts[s]} info" if s is Severity.INFO else _count(counts[s], s.value) for s in Severity]
    return f"Score {report.score}/100: {', '.join(parts)}."


def render_markdown(report: DoctorReport) -> str:
    """Render a report as GitHub-flavoured Markdown.

    Args:
        report: The report.

    Returns:
        The Markdown text, ending with a newline.
    """
    data = report.dataset
    source = data.repo_id if data.repo_id is not None else data.path
    robot = data.robot_type or "unknown"
    size = f"{_count(data.n_episodes, 'episode')}, {_count(data.n_frames, 'frame')} at {data.fps:g}\u00a0fps"
    lines = [
        "# Dataset doctor report",
        "",
        f"**{_cell(verdict(report))}**",
        "",
        "| Report | |",
        "| --- | --- |",
        f"| Dataset | `{_code(source or '')}` |",
        f"| Format | LeRobotDataset {_cell(data.codebase_version)}, robot `{_code(robot)}` |",
        f"| Size | {size} |",
        f"| Checked by | {_cell(report.generator)} |",
        "",
    ]
    if report.score is not None and report.has_errors:
        lines += ["An error caps the score at 50: fix the errors before training on this dataset.", ""]
    lines += _checks(report)
    for plot in report.plots:
        caption = _cell(plot.title) if plot.check_id is None else f"{plot.check_id} · {_cell(plot.title)}"
        lines += [f"![{_cell(plot.alt)}]({plot.path})", "", f"*{caption}*", ""]
    lines += _findings(report.findings)
    return "\n".join(lines).rstrip() + "\n"


def _checks(report: DoctorReport) -> list[str]:
    lost = points_lost(report)
    lines = [
        "## Checks",
        "",
        "| Check | Name | Status | Weight | Points lost |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for check in report.checks:
        points = "–" if check.status is CheckStatus.SKIPPED else f"{lost[check.check_id]:.1f}"
        cells = (check.check_id, _cell(check.title), _STATUS[check.status], str(check.weight), points)
        lines.append(f"| {' | '.join(cells)} |")
    skipped = [c for c in report.checks if c.status is CheckStatus.SKIPPED]
    if skipped:
        lines += ["", "Skipped checks are left out of the score:", ""]
        lines += [f"- **{c.check_id}** {_reason(c)}" for c in skipped]
    return [*lines, ""]


def _reason(check: CheckOutcome) -> str:
    reason = (check.skipped_reason or "").strip()
    return _cell(reason[:1].upper() + reason[1:]) if reason else "Skipped."


def _findings(findings: tuple[Finding, ...]) -> list[str]:
    if not findings:
        return ["## Findings", "", "None: every check that ran passed.", ""]
    lines = ["## Findings", ""]
    for finding in findings:
        lines += [
            f"### {finding.check_id} · {_cell(finding.title)}",
            "",
            f"**{_SEVERITY[finding.severity]}** · {_episodes(finding.episodes)}",
            "",
            finding.detail,
            "",
            f"**Fix.** {finding.fix}",
            "",
            f"[About {finding.check_id}]({finding.docs_url})",
            "",
        ]
    return lines


def episode_list(episodes: tuple[int, ...]) -> str:
    """Episode indices with runs shortened, e.g. `(0, 1, 2, 3, 7, 9, 10)` → `0–3, 7, 9, 10`.

    A habit found in every episode of a large dataset then takes a few characters, not thousands.
    """
    runs: list[list[int]] = []
    for index in episodes:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    parts = []
    for run in runs:
        if len(run) > _SHORTEST_RUN:
            parts.append(f"{run[0]}\u2013{run[-1]}")
        else:
            parts.extend(str(k) for k in run)
    return ", ".join(parts)


def _episodes(episodes: tuple[int, ...]) -> str:
    if not episodes:
        return "the whole dataset"
    shown = episode_list(episodes)
    return f"episode {shown}" if len(episodes) == 1 else f"episodes {shown} ({len(episodes)})"


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}" if n == 1 else f"{n:,} {word}s"


def _cell(text: str) -> str:
    """Text safe inside a table cell or a heading: no pipes or line breaks."""
    return text.replace("|", "\\|").replace("\n", " ")


def _code(text: str) -> str:
    return text.replace("`", "'").replace("|", "\\|")
