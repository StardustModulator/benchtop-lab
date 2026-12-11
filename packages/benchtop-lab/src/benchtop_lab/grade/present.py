# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Console output of `benchtop grade`: the plan, the results, the grade, verification and batch summaries.

Status is always a glyph and a word (`✓ met`, `✕ not met`, `▲ Merit`), never colour alone. Numbers are
right-aligned with intervals as `0.73 [0.64, 0.80]`, the interval muted. A stream that cannot encode Unicode
gets ASCII stand-ins, and `NO_COLOR` output has no ANSI codes (`benchtop_lab.console`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from rich import box
from rich.markup import escape
from rich.table import Table

from benchtop_grade.models import ArtifactCriterion, MetricCriterion, ReflectionCriterion
from benchtop_lab.console import STATUS_GLYPHS
from benchtop_lab.doctor.report import is_unicode

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from rich.console import Console

    from benchtop_grade.batch import BatchEntry
    from benchtop_grade.models import Criterion, CriterionResult, Results, Rubric
    from benchtop_grade.verify import VerifyReport
    from benchtop_lab.checkers import Measurement

__all__ = [
    "GRADE_LOOK",
    "criterion_label",
    "print_batch",
    "print_criteria",
    "print_measurement",
    "print_plan",
    "print_results",
    "print_verify",
]

GRADE_LOOK: Final = {
    "fail": ("error", "error", "Fail"),
    "pass": ("success", "success", "Pass"),
    "merit": ("success", "accent", "Merit"),
    "distinction": ("success", "accent", "Distinction"),
}
"""Grade level → (glyph key in `STATUS_GLYPHS`, style, word). An earned grade is `✓`; `▲` means a warning."""

_ASCII: Final = str.maketrans(
    {
        "\N{CHECK MARK}": "+",
        "\N{MULTIPLICATION X}": "x",
        "\N{BLACK UP-POINTING TRIANGLE}": "^",
        "\N{BULLET}": "*",
        "\N{MINUS SIGN}": "-",
        "\N{EN DASH}": "-",
        "\N{EM DASH}": "-",
        "\N{MIDDLE DOT}": "|",
        "\N{RIGHTWARDS ARROW}": "->",
        "\N{GREATER-THAN OR EQUAL TO}": ">=",
        "\N{LESS-THAN OR EQUAL TO}": "<=",
        "\N{NO-BREAK SPACE}": " ",
        "\N{HORIZONTAL ELLIPSIS}": "...",
        "\N{MULTIPLICATION SIGN}": "x",
    }
)
_ASCII_HEAD: Final = box.Box("    \n    \n -- \n    \n    \n    \n    \n    \n", ascii=True)


class _Look:
    """Unicode where the stream can encode it, ASCII otherwise."""

    def __init__(self, console: Console) -> None:
        self.unicode = is_unicode(console)
        self.head = box.SIMPLE_HEAD if self.unicode else _ASCII_HEAD

    def __call__(self, text: str) -> str:
        return text if self.unicode else text.translate(_ASCII).encode("ascii", "replace").decode()

    def glyph(self, key: str) -> str:
        return self(STATUS_GLYPHS[key])

    def signed(self, value: float) -> str:
        sign = "+" if value >= 0 else "\N{MINUS SIGN}"
        return self(f"{sign}{abs(value):.2f}")

    def number(self, value: float) -> str:
        return self(f"{value:.2f}".replace("-", "\N{MINUS SIGN}"))

    def interval(self, low: float, high: float, *, signed: bool = False) -> str:
        show = self.signed if signed else self.number
        return f"[muted]\\[{show(low)}, {show(high)}][/muted]"

    def table(self, *columns: tuple[str, bool]) -> Table:
        table = Table(box=self.head, pad_edge=False, header_style="accent", show_edge=False)
        for title, numeric in columns:
            table.add_column(title, justify="right" if numeric else "left", overflow="fold")
        return table


def _heading(console: Console, text: str) -> None:
    console.print()
    console.print(f"[accent]{escape(text)}[/accent]")


def _grade_text(look: _Look, level: str) -> str:
    glyph, style, word = GRADE_LOOK[level]
    return f"[{style}]{look.glyph(glyph)} {word}[/{style}]"


def criterion_label(criterion: Criterion) -> str:
    """A short name for a rubric criterion, e.g. `success_lb95 on nominal` or `reflection why`."""
    if isinstance(criterion, MetricCriterion):
        suites = ", ".join(criterion.suite_ids)
        group = f" per {criterion.group_by}" if criterion.group_by else ""
        policy = f" ({criterion.policy})" if criterion.policy else ""
        if criterion.policies is not None:
            policy = f" ({criterion.aggregate} of {', '.join(criterion.policies)})"
        return f"{criterion.metric}{group} on {suites}{policy}"
    if isinstance(criterion, ArtifactCriterion):
        return f"artifact {criterion.artifact}"
    if isinstance(criterion, ReflectionCriterion):
        return f"reflection {criterion.reflection}"
    return f"check {criterion.check}"


def print_plan(
    console: Console,
    rubric: Rubric,
    *,
    policies: Sequence[tuple[str, str]],
    run_dir: Path,
    official: bool,
    reason: str = "",
) -> None:
    """Print what is about to be graded: the project, each policy, the run folder and whether it is official.

    Args:
        console: Where to print.
        rubric: The rubric.
        policies: `(name, what was loaded)` per policy.
        run_dir: The run folder.
        official: Whether the run is official.
        reason: Why a practice run is not official, e.g. "--episodes 20".
    """
    look = _Look(console)
    dot = look("\N{MIDDLE DOT}")
    console.print(
        f"[accent]Grading {escape(rubric.project)}[/accent] [muted]{dot}[/muted] {escape(rubric.title)}"
    )
    rows = Table(box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0))
    rows.add_column(style="muted", no_wrap=True)
    rows.add_column(overflow="fold")
    for name, target in policies:
        rows.add_row(escape(name), escape(target))
    rows.add_row("run folder", escape(str(run_dir)))
    console.print(rows)
    if not official:
        console.print(
            f"[warning]{look.glyph('warning')} Practice run[/warning] ({escape(reason)}): "
            "the grade shows what these episodes would earn, not an official grade."
        )


def _suite_table(look: _Look, results: Results) -> Table:
    table = look.table(
        ("Policy", False), ("Suite", False), ("Successes", True), ("Rate", True), ("95% interval", True)
    )
    for policy in results.policies:
        for suite in policy.suites:
            table.add_row(
                escape(policy.id),
                escape(suite.suite_id),
                f"{suite.successes}/{suite.n}",
                look.number(suite.rate),
                look.interval(suite.lb95, suite.ub95),
            )
    return table


def _comparison_table(look: _Look, results: Results) -> Table:
    table = look.table(
        ("Suite", False),
        ("Difference", False),
        ("A \N{MINUS SIGN} B", True),
        ("95% interval", True),
        ("Verdict", False),
    )
    for comparison in results.comparisons:
        differ = comparison.diff_lb95 > 0 or comparison.diff_ub95 < 0
        if differ:
            better = comparison.policy_a if comparison.diff > 0 else comparison.policy_b
            verdict = f"[success]{look.glyph('success')} {escape(better)} is better[/success]"
        else:
            verdict = f"[muted]{look.glyph('info')} cannot tell apart[/muted]"
        table.add_row(
            escape(comparison.suite_id),
            escape(look(f"{comparison.policy_a} \N{MINUS SIGN} {comparison.policy_b}")),
            look.signed(comparison.diff),
            look.interval(comparison.diff_lb95, comparison.diff_ub95, signed=True),
            verdict,
        )
    return table


def _criteria_table(look: _Look, criteria: Sequence[CriterionResult]) -> Table:
    table = look.table(("Level", False), ("Criterion", False), ("Status", False), ("Detail", False))
    for result in criteria:
        status = (
            f"[success]{look.glyph('success')} met[/success]"
            if result.met
            else f"[error]{look.glyph('error')} not met[/error]"
        )
        table.add_row(
            GRADE_LOOK[result.level][2],
            escape(criterion_label(result.criterion)),
            status,
            escape(look(result.detail.replace("`", ""))),
        )
    return table


def print_criteria(
    console: Console, criteria: Sequence[CriterionResult], *, heading: str = "Criteria"
) -> None:
    """Print criterion results as the grade's criteria table, under a heading.

    Args:
        console: Where to print.
        criteria: The results to show, in order.
        heading: The heading above the table.
    """
    _heading(console, heading)
    console.print(_criteria_table(_Look(console), criteria))


def print_results(
    console: Console, results: Results, path: Path, *, command: str, report: Path | None = None
) -> None:
    """Print the suite results, comparisons, every criterion, the grade and what to run next.

    Args:
        console: Where to print.
        results: The results.
        path: Where `results.json` was written.
        command: The command that verifies this run, shown as the next step.
        report: The HTML report card, if one was written.
    """
    look = _Look(console)
    if not results.checks_only:
        _heading(console, "Suites")
        console.print(_suite_table(look, results))
    if results.comparisons:
        _heading(console, "Comparisons")
        console.print(_comparison_table(look, results))
        note = "Policies differ only when the interval of the difference excludes zero (Newcombe, 95%)."
        console.print(f"[muted]{note}[/muted]")
    _heading(console, "Criteria")
    console.print(_criteria_table(look, results.grade.criteria))
    console.print()
    practice = "" if results.official else " [warning](practice run, not official)[/warning]"
    console.print(f"Grade: {_grade_text(look, results.grade.level)}{practice}")
    console.print(f"[muted]Results:[/muted] {escape(str(path))}")
    if report is not None:
        console.print(f"[muted]Report:[/muted]  {escape(str(report))}")
    # Never wrapped: a command broken across lines cannot be copied and run.
    console.print(f"[muted]Verify:[/muted]  {escape(command)}", soft_wrap=True)


def print_measurement(
    console: Console, measurement: Measurement, rubric: Rubric, *, heading: str = "Measured from your hand-in"
) -> None:
    """Print the checks a project's checker measured from the hand-in, with where each came from.

    Args:
        console: Where to print.
        measurement: What the checker measured.
        rubric: The rubric, for each check's unit.
        heading: The heading above the table.
    """
    look = _Look(console)
    units = {check.id: check.unit for check in rubric.checks}
    _heading(console, heading)
    table = look.table(("Check", False), ("Value", True), ("From", False))
    for item in measurement.checks:
        if item.value is None:
            value = f"[warning]{look.glyph('warning')} none[/warning]"
        else:
            unit = units.get(item.check) or ""
            gap = " " if unit and not unit.startswith("/") else ""  # "97/100", but "100 %"
            value = escape(look(f"{item.value:g}{gap}{unit}"))
        table.add_row(escape(item.check), value, escape(look(item.detail.replace("`", ""))))
    console.print(table)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def print_verify(
    console: Console,
    report: VerifyReport,
    results: Results,
    path: Path,
    *,
    sample_seed: int | None,
    loaded: bool = True,
) -> None:
    """Print what verification checked and found, ending with a verdict and the next step.

    Args:
        console: Where to print.
        report: What verification found.
        results: The verified results.
        path: Their file.
        sample_seed: Seed of the re-run sample, shown so the check can be repeated; `None` when none ran.
        loaded: `False` when the policies could not be loaded: only the static findings are shown, and the
            load error follows.
    """
    look = _Look(console)
    when = results.created_at_utc.strftime("%Y-%m-%d %H:%M UTC")
    kind = "official" if results.official else "practice"
    about = f"({escape(results.project)}, {when}, {kind})"
    console.print(f"[accent]Verifying {escape(str(path))}[/accent] [muted]{about}[/muted]")
    if report.checks:
        matched = sum(not check.differences for check in report.checks)
        rule = (
            "same platform: every field must match"
            if report.same_platform
            else (
                "other platform: success and instruction compared, "
                f"up to {_plural(report.tolerance, 'success flip')} tolerated"
            )
        )
        console.print(
            f"Re-ran {_plural(len(report.checks), 'episode')} (sample seed {sample_seed}); {matched} match "
            f"their record [muted]({rule})[/muted]."
        )
    elif results.checks_only:
        console.print(
            "[muted]This run graded no policy, so there are no episodes to re-run: static checks only. "
            "The checks were measured from the hand-in when it was graded.[/muted]"
        )
    elif report.stale:
        console.print("[muted]No episode was re-run: a task changed since this run.[/muted]")
    elif loaded:
        console.print("[muted]No episode was re-run (--sample 0): static checks only.[/muted]")
    for finding in report.findings:
        style, glyph = ("warning", "warning") if finding.kind == "stale" else ("error", "error")
        message = escape(look(finding.message.replace("`", "")))
        console.print(f"[{style}]{look.glyph(glyph)} {finding.kind}[/{style}] {message}", soft_wrap=True)
    if not loaded:
        return
    console.print()
    level = GRADE_LOOK[results.grade.level][2]
    regrade = (
        f"benchtop grade {results.project} --out <new folder>"
        if results.checks_only
        else f"benchtop grade {results.project} --policy NAME=PATH --out <new folder>"
    )
    if report.verified:
        what = "stands" if report.checks else "is consistent (static checks only; no episode was re-run)"
        console.print(
            f"[success]{look.glyph('success')} Verified[/success]: the recorded grade {level} {what}."
        )
    elif report.stale:
        console.print(
            f"[warning]{look.glyph('warning')} Stale[/warning]: a task changed since this run, so the "
            "grade must be redone with this version of Benchtop Lab."
        )
        console.print(f"  [muted]Next:[/muted] {escape(regrade)}")
    else:
        console.print(
            f"[error]{look.glyph('error')} Not verified[/error]: "
            f"{_plural(len(report.findings), 'problem')} above."
        )
        console.print(
            "  [muted]Next:[/muted] if the rubric, salt or checkpoint changed on purpose, regrade: "
            f"{escape(regrade)}; otherwise treat this results.json as unreliable."
        )


def print_batch(console: Console, entries: Sequence[BatchEntry], summary: Path) -> None:
    """Print one row per submission and where `grades.csv` was written."""
    look = _Look(console)
    _heading(console, "Submissions")
    table = look.table(("Submission", False), ("Grade", False), ("Note", False))
    for entry in entries:
        if entry.level is None:
            grade = f"[error]{look.glyph('error')} not graded[/error]"
            note = escape(look((entry.error or "").replace("`", "")))
        else:
            grade = _grade_text(look, entry.level)
            note = "" if entry.official else "[warning]practice[/warning]"
        table.add_row(escape(entry.name), grade, note)
    console.print(table)
    graded = sum(entry.level is not None for entry in entries)
    console.print(f"Graded {graded} of {len(entries)}. [muted]Summary:[/muted] {escape(str(summary))}")
