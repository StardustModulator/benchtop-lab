# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The benchmark report as an aligned plain-text table.

No colour and no terminal codes, so it reads the same in a terminal (light or dark), a pipe, a CI log or a
file. Rows stay within 80 columns; notes that would widen the table become numbered footnotes. Status is a
glyph and a word: `✓ meets`, `✕ misses`, `• no budget`, `• skipped`.
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from benchtop_sim.benchmark import BenchmarkReport, Measurement

__all__ = ["format_report"]

_WIDTH: Final[int] = 80
_DECIMALS: Final[dict[str, int]] = {"ms": 2}  # rates get one decimal below 1,000 and none from there on
_HEADER: Final[tuple[str, ...]] = ("Measurement", "Result", "Unit", "Budget (PLAN §6.6)", "Status")


def _wrap(text: str, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width=_WIDTH, subsequent_indent=indent, break_on_hyphens=False) or [""]


def _number(value: float | None, unit: str) -> str:
    if value is None:
        return "–"
    # Whole numbers from 1,000 up keep the Result column at most 7 wide ("999,999"), so the table fits in
    # 80 columns on fast machines too; a tenth of a step per second is noise at that size anyway.
    decimals = _DECIMALS.get(unit, 0 if abs(value) >= 1_000 else 1)  # noqa: PLR2004
    return f"{value:,.{decimals}f}"


def _status(m: Measurement) -> str:
    if m.value is None:
        return "• skipped"
    if m.passed is None:
        return "• no budget"
    return "✓ meets" if m.passed else "✕ misses"


def format_report(report: BenchmarkReport) -> str:
    """The report as an aligned plain-text table.

    Examples:
        >>> from benchtop_sim.benchmark import BenchmarkReport, Measurement
        >>> rows = (
        ...     Measurement("State-only step", 2500.0, "steps/s", "≥ 2,000 steps/s", True),
        ...     Measurement("reset(), first", 101.25, "ms", detail="one-off"),
        ... )
        >>> print(format_report(BenchmarkReport("reach", rows, {"mujoco": "4.0.1"})))
        Benchtop throughput benchmark · task reach · one process
        mujoco 4.0.1
        <BLANKLINE>
        Measurement         Result  Unit     Budget (PLAN §6.6)  Status
        State-only step      2,500  steps/s  ≥ 2,000 steps/s     ✓ meets
        reset(), first [1]  101.25  ms                           • no budget
        <BLANKLINE>
        [1] one-off
    """
    notes: list[str] = []
    body = []
    for m in report.measurements:
        name = m.name
        if m.detail:
            notes.append(m.detail)
            name = f"{name} [{len(notes)}]"
        body.append((name, _number(m.value, m.unit), m.unit, m.budget or "", _status(m)))
    widths = [max(len(row[i]) for row in (_HEADER, *body)) for i in range(len(_HEADER))]

    def line(row: tuple[str, ...]) -> str:
        rest = (cell.ljust(width) for cell, width in zip(row[2:], widths[2:], strict=True))
        return "  ".join([row[0].ljust(widths[0]), row[1].rjust(widths[1]), *rest]).rstrip()

    machine = " · ".join(f"{key} {value}" for key, value in report.machine.items())
    lines = [f"Benchtop throughput benchmark · task {report.task} · one process", *_wrap(machine), ""]
    lines += [line(_HEADER), *(line(row) for row in body)]
    if notes:
        lines.append("")
        for k, note in enumerate(notes, start=1):
            lines += textwrap.wrap(
                f"[{k}] {note}", width=_WIDTH, subsequent_indent="    ", break_on_hyphens=False
            )
    return "\n".join(lines)
