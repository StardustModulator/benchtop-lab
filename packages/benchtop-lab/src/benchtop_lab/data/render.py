# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Print a dataset doctor report to the terminal.

The layout follows `benchtop doctor`: a heading, a table of checks (blocks on narrow terminals), what to fix,
and a one-line verdict. Every status has a word as well as a glyph and a colour; numbers are right-aligned;
plain ASCII is used when the stream cannot encode Unicode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from rich import box
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from benchtop_data.markdown import episode_list
from benchtop_lab.console import STATUS_GLYPHS
from benchtop_lab.doctor.report import NARROW_COLUMNS, is_unicode

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_data.models import CheckOutcome, DoctorReport, Finding

__all__ = ["Gate", "print_report", "print_verdict"]

_ASCII: Final = {"success": "+", "warning": "!", "error": "x", "info": "-", "skipped": "-"}
_ASCII_TEXT: Final = str.maketrans(
    {
        "\N{EN DASH}": "-",
        "\N{EM DASH}": "-",
        "\N{NO-BREAK SPACE}": " ",
        "\N{NARROW NO-BREAK SPACE}": " ",
        "\N{DEGREE SIGN}": " deg",
        "\N{MULTIPLICATION SIGN}": "x",
        "\N{HORIZONTAL ELLIPSIS}": "...",
        "\N{RIGHTWARDS ARROW}": "->",
        "\N{PLUS-MINUS SIGN}": "+/-",
        "\N{MINUS SIGN}": "-",
    }
)
_STATUS_STYLE: Final = {"passed": "success", "warned": "warning", "failed": "error", "skipped": "muted"}
_SEVERITY_STYLE: Final = {"error": "error", "warning": "warning", "info": "muted"}
_GLYPH_KEY: Final = {
    "passed": "success",
    "warned": "warning",
    "failed": "error",
    "skipped": "skipped",
    "error": "error",
    "warning": "warning",
    "info": "info",
}


@dataclass(frozen=True, slots=True)
class Gate:
    """When a report fails a CI run: errors (unless `never`), warnings too, or a score below a minimum.

    Attributes:
        fail_on: `error`, `warning` or `never`.
        min_score: The lowest passing score, or `None`.
    """

    fail_on: Literal["error", "warning", "never"] = "error"
    min_score: int | None = None

    def reasons(self, report: DoctorReport) -> list[str]:
        """Why the report fails the gate; empty when it passes."""
        counts = {severity.value: n for severity, n in report.counts().items()}
        reasons = []
        if self.fail_on in {"error", "warning"} and counts["error"]:
            reasons.append(_plural(counts["error"], "error"))
        if self.fail_on == "warning" and counts["warning"]:
            reasons.append(_plural(counts["warning"], "warning"))
        if self.min_score is not None and (report.score is None or report.score < self.min_score):
            shown = "no score" if report.score is None else f"score {report.score}"
            reasons.append(f"{shown} (minimum {self.min_score})")
        return reasons

    def describe(self) -> str:
        """The rule in words, e.g. `--fail-on error`."""
        rule = f"--fail-on {self.fail_on}"
        return rule if self.min_score is None else f"{rule} --min-score {self.min_score}"


class _Look:
    """Glyphs and text for one console: Unicode where the stream can encode it, ASCII otherwise."""

    def __init__(self, console: Console) -> None:
        self.unicode = is_unicode(console)

    def text(self, value: str) -> str:
        if self.unicode:
            return value
        return value.translate(_ASCII_TEXT).encode("ascii", "replace").decode()

    def glyph(self, key: str) -> str:
        name = _GLYPH_KEY[key]
        if not self.unicode:
            return _ASCII[name]
        return "\N{EN DASH}" if name == "skipped" else STATUS_GLYPHS[name]

    def status(self, check: CheckOutcome) -> Text:
        word = check.status.value
        return Text(f"{self.glyph(word)} {word}", style=_STATUS_STYLE[word])

    def severity(self, finding: Finding) -> Text:
        word = finding.severity.value
        return Text(f"{self.glyph(word)} {word}", style=_SEVERITY_STYLE[word])


def print_report(
    report: DoctorReport, console: Console, *, gate: Gate, notes: list[str] | None = None
) -> None:
    """Print a report: what was examined, the checks, the findings with their fixes, and the gate's verdict.

    Args:
        report: The doctor's report.
        console: Where to print (`benchtop_lab.console.make_console`).
        gate: The rule that decides the exit status.
        notes: Remarks about how the dataset was read (e.g. where D11's area came from), printed muted.
    """
    from benchtop_data.markdown import points_lost  # noqa: PLC0415

    look = _Look(console)
    data = report.dataset
    source = data.repo_id if data.repo_id is not None else data.path
    console.print()
    console.print(
        Text.assemble(("Dataset doctor", "accent"), "  ", (look.text(source or ""), "")), soft_wrap=True
    )
    size = " \N{MIDDLE DOT} ".join(
        (
            _plural(data.n_episodes, "episode"),
            _plural(data.n_frames, "frame"),
            f"{data.fps:g} fps",
            data.robot_type or "robot type unknown",
            f"LeRobotDataset {data.codebase_version}",
        )
    )
    console.print(Text(look.text(size), style="muted"))
    for note in notes or ():
        console.print(Text(look.text(note), style="muted"))
    console.print()
    lost = points_lost(report)
    if console.width < NARROW_COLUMNS:
        _blocks(report, console, look, lost)
    else:
        _table(report, console, look, lost)
    _skipped(report, console, look)
    _findings(report, console, look)
    _verdict(report, console, look, gate)


def _table(report: DoctorReport, console: Console, look: _Look, lost: dict[str, float]) -> None:
    table = Table(
        box=box.SIMPLE_HEAD if look.unicode else box.ASCII2,
        pad_edge=False,
        header_style="accent",
        expand=False,
    )
    table.add_column("Check", no_wrap=True)
    table.add_column("Name", overflow="fold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Weight", justify="right", no_wrap=True)
    table.add_column("Points lost", justify="right", no_wrap=True)
    for check in report.checks:
        skipped = check.status.value == "skipped"
        table.add_row(
            check.check_id,
            look.text(check.title),
            look.status(check),
            str(check.weight),
            Text(
                "\N{EN DASH}"
                if skipped and look.unicode
                else "-"
                if skipped
                else f"{lost[check.check_id]:.1f}"
            ),
        )
    console.print(table)


def _blocks(report: DoctorReport, console: Console, look: _Look, lost: dict[str, float]) -> None:
    for check in report.checks:
        line = look.status(check)
        line.append(f"  {check.check_id} {look.text(check.title)}", style="bold")
        points = lost[check.check_id]
        if points > 0:
            minus = "\N{MINUS SIGN}" if look.unicode else "-"
            line.append(f"  {minus}{points:.1f} pts", style="muted")
        console.print(line)
    console.print()


def _skipped(report: DoctorReport, console: Console, look: _Look) -> None:
    skipped = [c for c in report.checks if c.status.value == "skipped"]
    if not skipped:
        return
    console.print(Text("Skipped (left out of the score)", style="accent"))
    for check in skipped:
        reason = look.text(check.skipped_reason or "")
        console.print(Padding(Text(f"{check.check_id}: {reason}", style="muted"), (0, 0, 0, 2), expand=False))
    console.print()


def _findings(report: DoctorReport, console: Console, look: _Look) -> None:
    if not report.findings:
        return
    console.print(Text("Findings", style="accent"))
    for finding in report.findings:
        head = look.severity(finding)
        head.append(f"  {finding.check_id} \N{MIDDLE DOT} " if look.unicode else f"  {finding.check_id} - ")
        head.append(look.text(finding.title), style="bold")
        console.print(Padding(head, (0, 0, 0, 2), expand=False))
        if finding.episodes:
            shown = look.text(episode_list(finding.episodes))
            word = "Episode" if len(finding.episodes) == 1 else "Episodes"
            console.print(Padding(Text(f"{word} {shown}"), (0, 0, 0, 4), expand=False))
        console.print(Padding(Text(look.text(finding.detail)), (0, 0, 0, 4), expand=False))
        fix = Text("Fix: ", style="muted")
        fix.append(look.text(finding.fix))
        console.print(Padding(fix, (0, 0, 0, 4), expand=False))
        # One unwrapped line, so the link can be opened from any terminal.
        console.print(Text(f"    {finding.docs_url}", style="muted"), soft_wrap=True)
        console.print()


def print_verdict(
    report: DoctorReport, console: Console, *, gate: Gate, notes: list[str] | None = None
) -> None:
    """Print only the notes and the one-line verdict (for `--json` and `--markdown`, on standard error).

    Args:
        report: The doctor's report.
        console: Where to print.
        gate: The rule that decides the exit status.
        notes: Remarks about how the dataset was read, printed muted.
    """
    look = _Look(console)
    for note in notes or ():
        console.print(Text(look.text(note), style="muted"))
    _verdict(report, console, look, gate)


def _verdict(report: DoctorReport, console: Console, look: _Look, gate: Gate) -> None:
    from benchtop_data.markdown import verdict  # noqa: PLC0415

    reasons = gate.reasons(report)
    sentence = look.text(verdict(report))
    if reasons:
        line = Text(
            f"{look.glyph('error')} {sentence} Fails {gate.describe()}: {'; '.join(reasons)}.", style="error"
        )
    else:
        line = Text(f"{look.glyph('passed')} {sentence} Passes {gate.describe()}.", style="success")
    console.print(line, soft_wrap=True)  # one line, so CI logs can be searched for it


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"
