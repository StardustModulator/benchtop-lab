# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Figures for the doctor report: where the score went, as a self-contained SVG (`doctor-points.svg`).

One horizontal bar per check that ran, on a shared axis of points (0 to a round maximum), labelled directly
with the number and the status in words (never colour alone). Colours are the design tokens of the docs
site (ADR-025): ochre for a warning, raspberry for an error, charcoal ink on paper; a dark variant (paper ink
on charcoal) follows `prefers-color-scheme`. The figure paints its own background, so it stays readable on
a light page viewed with a dark system theme and the reverse. The SVG has a `<title>` and a `<desc>` listing
every value, for screen readers.
"""

from html import escape
from typing import Final

from benchtop_data.markdown import points_lost
from benchtop_data.models import DoctorReport
from benchtop_data.scoring import CheckStatus

__all__ = ["POINTS_FIGURE", "axis_maximum", "points_figure"]

POINTS_FIGURE: Final = "doctor-points.svg"
"""File name of the points figure, beside `doctor-report.md`."""

_WIDTH: Final = 560
_ROW: Final = 24
_TOP: Final = 64
_LABEL_X: Final = 12
_NAME_X: Final = 52
_BAR_X: Final = 222
_BAR_MAX: Final = 200
_VALUE_X: Final = _WIDTH - 12
_AXIS_STEPS: Final = (1, 2, 5, 10, 20, 25, 50, 100)
_ID: Final = "doctor-points"
_STYLE: Final = """
  .bg { fill: #F2F1EC; }
  text { font-family: Geist, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         font-size: 13px; fill: #1F1F1F; font-variant-numeric: tabular-nums; }
  .title { font-size: 16px; font-weight: 600; }
  .muted { fill: #4F4E4A; }
  .id { font-family: "Geist Mono", ui-monospace, "SF Mono", Menlo, monospace; fill: #4F4E4A; }
  .rule { stroke: #7E7B74; stroke-width: 1; }
  .warned { fill: #8A5200; }
  .failed { fill: #B3245A; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #1F1F1F; }
    text { fill: #F2F1EC; }
    .muted, .id { fill: #C5C4C0; }
    .rule { stroke: #82817D; }
    .warned { fill: #E8A93B; }
    .failed { fill: #FF8FB3; }
  }
"""


def axis_maximum(largest: float) -> int:
    """The round number of points the axis ends at: the smallest of 1, 2, 5, 10, 20, 25, 50, 100 that fits."""
    return next((step for step in _AXIS_STEPS if largest <= step), 100)


def points_figure(report: DoctorReport) -> str | None:
    """Draw the points each check cost, or `None` when no check ran.

    The bars share one axis from 0 to a round number of points (`axis_maximum`), labelled under the bars,
    so a bar's length is its points, not its share of the largest loss. The figure paints its own
    background (paper, or charcoal in the dark variant), so its text stays readable on any page.

    Args:
        report: The doctor's report.

    Returns:
        The SVG document as text.
    """
    ran = [c for c in report.checks if c.status is not CheckStatus.SKIPPED]
    if not ran or report.score is None:
        return None
    lost = points_lost(report)
    top = axis_maximum(max(lost[c.check_id] for c in ran))
    bottom = _TOP + _ROW * len(ran)
    height = bottom + 60
    title = f"Points lost per check (score {report.score}/100)"
    description = "; ".join(
        f"{c.check_id} {c.title}: {lost[c.check_id]:.1f} points, {c.status.value}" for c in ran
    )
    rows = []
    for k, check in enumerate(ran):
        y = _TOP + _ROW * k
        points = lost[check.check_id]
        rows.append(f'<text class="id" x="{_LABEL_X}" y="{y + 16}">{check.check_id}</text>')
        rows.append(f'<text x="{_NAME_X}" y="{y + 16}">{escape(check.title)}</text>')
        label = f"{points:.1f} pts · {check.status.value}"
        if points > 0:
            width = max(_BAR_MAX * points / top, 2.0)
            rows.append(
                f'<rect class="{check.status.value}" x="{_BAR_X}" y="{y + 5}" '
                f'width="{width:.1f}" height="14" rx="2"/>'
            )
            rows.append(f'<text x="{_VALUE_X}" y="{y + 16}" text-anchor="end">{escape(label)}</text>')
        else:
            rows.append(
                f'<text class="muted" x="{_VALUE_X}" y="{y + 16}" text-anchor="end">{escape(label)}</text>'
            )
    end = _BAR_X + _BAR_MAX
    axis = [
        f'<line class="rule" x1="{_BAR_X}" y1="{_TOP}" x2="{_BAR_X}" y2="{bottom + 4}"/>',
        f'<line class="rule" x1="{_BAR_X}" y1="{bottom + 4}" x2="{end}" y2="{bottom + 4}"/>',
        f'<line class="rule" x1="{end}" y1="{bottom}" x2="{end}" y2="{bottom + 8}"/>',
        f'<text class="muted" x="{_BAR_X}" y="{bottom + 20}" text-anchor="middle">0</text>',
        f'<text class="muted" x="{end}" y="{bottom + 20}" text-anchor="middle">{top} points</text>',
    ]
    skipped = [c.check_id for c in report.checks if c.status is CheckStatus.SKIPPED]
    note = f"Skipped, left out of the score: {', '.join(skipped)}." if skipped else "Every check ran."
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {height}" width="{_WIDTH}" '
            f'height="{height}" role="img" aria-labelledby="{_ID}-title {_ID}-desc">',
            f'<title id="{_ID}-title">{escape(title)}</title>',
            f'<desc id="{_ID}-desc">{escape(description)}. {escape(note)}</desc>',
            f"<style>{_STYLE}</style>",
            f'<rect class="bg" x="0" y="0" width="{_WIDTH}" height="{height}"/>',
            f'<text class="title" x="{_LABEL_X}" y="26">{escape(title)}</text>',
            f'<text class="muted" x="{_LABEL_X}" y="46">Bar length: points of the 100 each check cost '
            f"(axis 0 to {top}); an error also caps the score at 50.</text>",
            *rows,
            *axis,
            f'<text class="muted" x="{_LABEL_X}" y="{bottom + 44}">{escape(note)}</text>',
            "</svg>",
            "",
        ]
    )
