# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Human-readable output of `benchtop doctor`: a status table, the fixes, and a one-line verdict.

Status is never colour-only (ui-excellence skill): every row carries a glyph and a word, so the output reads
the same with `NO_COLOR`, in a pipe and on light or dark terminals. Terminals narrower than 60 columns get one
stacked block per check instead of a table, and a stream that cannot encode Unicode (a Windows code page, or
`PYTHONIOENCODING=ascii`) gets ASCII glyphs: the doctor is what people run on machines that are not set up.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from benchtop_lab.console import STATUS_GLYPHS
from benchtop_lab.doctor.checks import DoctorReport, Status

__all__ = ["is_unicode", "print_report", "verdict"]

NARROW_COLUMNS: Final = 60
"""Below this width the table would squeeze the Result column, so each check is printed as a block."""

_SEMANTIC: Final[Mapping[Status, str]] = MappingProxyType(
    {Status.PASS: "success", Status.WARN: "warning", Status.FAIL: "error", Status.SKIP: "info"}
)
_STYLE: Final[Mapping[Status, str]] = MappingProxyType(
    {Status.PASS: "success", Status.WARN: "warning", Status.FAIL: "error", Status.SKIP: "muted"}
)
ASCII_GLYPHS: Final[Mapping[str, str]] = MappingProxyType(
    {"success": "+", "warning": "!", "error": "x", "info": "-"}
)
_ASCII_SIMPLE_HEAD: Final = box.Box("    \n    \n -- \n    \n    \n    \n    \n    \n", ascii=True)
_ASCII_TEXT: Final = str.maketrans({"\N{MULTIPLICATION SIGN}": "x", "\N{HORIZONTAL ELLIPSIS}": "..."})


def is_unicode(console: Console) -> bool:
    """Whether the console's stream can encode Unicode (UTF-8, UTF-16, ...)."""
    return console.encoding.lower().replace("_", "-").startswith("utf")


class _Look:
    """Glyphs and text for one console: Unicode where the stream can encode it, ASCII otherwise."""

    def __init__(self, console: Console) -> None:
        self.unicode = is_unicode(console)
        self.glyphs = STATUS_GLYPHS if self.unicode else ASCII_GLYPHS

    def text(self, value: str) -> str:
        return value if self.unicode else value.translate(_ASCII_TEXT).encode("ascii", "replace").decode()

    def glyph(self, status: Status) -> str:
        return self.glyphs[_SEMANTIC[status]]

    def label(self, status: Status) -> Text:
        return Text(f"{self.glyph(status)} {status.value}", style=_STYLE[status])


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def verdict(report: DoctorReport) -> str:
    """Summarise a report in one plain sentence.

    Args:
        report: The report to summarise.

    Returns:
        `Ready ...` with the counts, or `Not ready ...` with the number of required checks that failed.
    """
    if not report.ok:
        failed = sum(result.required and result.status is Status.FAIL for result in report.results)
        return (
            f"Not ready: {_plural(failed, 'required check')} failed. "
            "Apply the fixes above, then run: benchtop doctor"
        )
    parts = [f"{report.count(Status.PASS)} passed"]
    if report.count(Status.WARN):
        parts.append(_plural(report.count(Status.WARN), "warning"))
    if report.count(Status.FAIL):
        parts.append(f"{report.count(Status.FAIL)} optional failed")
    if report.count(Status.SKIP):
        parts.append(f"{report.count(Status.SKIP)} skipped")
    return f"Ready: {', '.join(parts)}."


def print_report(report: DoctorReport, console: Console) -> None:
    """Print the report as a table, followed by the fixes and the verdict.

    Args:
        report: The report from `run_checks`.
        console: The console to print to (use `benchtop_lab.console.make_console`).
    """
    look = _Look(console)
    console.print()
    console.print("[accent]Benchtop Lab doctor[/accent]")
    if console.width < NARROW_COLUMNS:
        _print_blocks(report, console, look)
    else:
        _print_table(report, console, look)

    to_fix = [r for r in report.results if r.fix and r.status in {Status.FAIL, Status.WARN}]
    if to_fix:
        console.print("[accent]How to fix[/accent]")
        for result in to_fix:
            style = _STYLE[result.status]
            need = "required" if result.required and result.status is Status.FAIL else "recommended"
            title = escape(look.text(result.title))
            console.print(f"  [{style}]{look.glyph(result.status)}[/{style}] {title} [muted]({need})[/muted]")
            # One unwrapped line, so a long command can be copied in one piece.
            console.print(Text(f"    {look.text(result.fix or '')}"), soft_wrap=True)
        console.print()

    status = Status.PASS if report.ok else Status.FAIL
    style = _STYLE[status]
    sentence = escape(look.text(verdict(report)))
    console.print(f"[{style}]{look.glyph(status)} {sentence}[/{style}]", soft_wrap=True)


def _print_table(report: DoctorReport, console: Console, look: _Look) -> None:
    lines = box.SIMPLE_HEAD if look.unicode else _ASCII_SIMPLE_HEAD
    table = Table(box=lines, pad_edge=False, header_style="accent")
    table.add_column("Status", no_wrap=True)
    table.add_column("Check", no_wrap=True)
    table.add_column("Result", overflow="fold")
    for result in report.results:
        table.add_row(look.label(result.status), look.text(result.title), Text(look.text(result.summary)))
    console.print(table)


def _print_blocks(report: DoctorReport, console: Console, look: _Look) -> None:
    for result in report.results:
        line = look.label(result.status)
        line.append(f"  {look.text(result.title)}", style="bold")
        console.print(line)
        console.print(Padding(Text(look.text(result.summary)), (0, 0, 0, 4)))
    console.print()
