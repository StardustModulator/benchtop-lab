# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Figures for the doctor report: where the score went, as a self-contained SVG (`doctor-points.svg`).

One horizontal bar per check that ran, its length the points of the 100 the check cost, labelled directly
with the number and the status in words (never colour alone). Colours are the design tokens of the docs
site (ADR-025): ochre for a warning, raspberry for an error, charcoal ink on a transparent background, with a
dark-theme variant chosen by `prefers-color-scheme`, so the file reads the same on GitHub, in the docs and in
an editor. The SVG has a `<title>` and a `<desc>` listing every value, for screen readers.
"""

from html import escape
from typing import Final

from benchtop_data.markdown import points_lost
from benchtop_data.models import DoctorReport
from benchtop_data.scoring import CheckStatus

__all__ = ["POINTS_FIGURE", "points_figure"]

POINTS_FIGURE: Final = "doctor-points.svg"
"""File name of the points figure, beside `doctor-report.md`."""

_WIDTH: Final = 680
_ROW: Final = 26
_TOP: Final = 58
_LABEL_X: Final = 16
_BAR_X: Final = 250
_BAR_MAX: Final = 300
_VALUE_X: Final = _WIDTH - 16
_STYLE: Final = """
  text { font-family: Geist, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         font-size: 13px; fill: #1F1F1F; font-variant-numeric: tabular-nums; }
  .title { font-size: 16px; font-weight: 600; }
  .muted { fill: #4F4E4A; }
  .id { font-family: "Geist Mono", ui-monospace, "SF Mono", Menlo, monospace; fill: #4F4E4A; }
  .rule { stroke: #7E7B74; stroke-width: 1; }
  .warned { fill: #8A5200; }
  .failed { fill: #B3245A; }
  @media (prefers-color-scheme: dark) {
    text { fill: #F2F1EC; }
    .muted, .id { fill: #C5C4C0; }
    .rule { stroke: #82817D; }
    .warned { fill: #E8A93B; }
    .failed { fill: #FF8FB3; }
  }
"""


def points_figure(report: DoctorReport) -> str | None:
    """Draw the points each check cost, or `None` when no check ran.

    Args:
        report: The doctor's report.

    Returns:
        The SVG document as text.
    """
    ran = [c for c in report.checks if c.status is not CheckStatus.SKIPPED]
    if not ran or report.score is None:
        return None
    lost = points_lost(report)
    scale = max(1.0, *(lost[c.check_id] for c in ran))
    height = _TOP + _ROW * len(ran) + 44
    title = f"Points lost per check (score {report.score}/100)"
    description = "; ".join(
        f"{c.check_id} {c.title}: {lost[c.check_id]:.1f} points, {c.status.value}" for c in ran
    )
    rows = []
    for k, check in enumerate(ran):
        y = _TOP + _ROW * k
        points = lost[check.check_id]
        rows.append(f'<text class="id" x="{_LABEL_X}" y="{y + 17}">{check.check_id}</text>')
        rows.append(f'<text x="{_LABEL_X + 44}" y="{y + 17}">{escape(check.title)}</text>')
        if points > 0:
            width = max(_BAR_MAX * points / scale, 2.0)
            rows.append(
                f'<rect class="{check.status.value}" x="{_BAR_X}" y="{y + 6}" '
                f'width="{width:.1f}" height="14" rx="2"/>'
            )
            label = f"{points:.1f} · {check.status.value}"
            rows.append(f'<text x="{_VALUE_X}" y="{y + 17}" text-anchor="end">{escape(label)}</text>')
        else:
            rows.append(
                f'<text class="muted" x="{_VALUE_X}" y="{y + 17}" text-anchor="end">0 · passed</text>'
            )
    bottom = _TOP + _ROW * len(ran)
    skipped = [c.check_id for c in report.checks if c.status is CheckStatus.SKIPPED]
    note = f"Skipped, left out of the score: {', '.join(skipped)}." if skipped else "Every check ran."
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {height}" width="{_WIDTH}" '
            f'height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}. {escape(note)}</desc>',
            f"<style>{_STYLE}</style>",
            f'<text class="title" x="{_LABEL_X}" y="26">{escape(title)}</text>',
            f'<text class="muted" x="{_LABEL_X}" y="46">Bar length: points of the 100 each check cost; '
            "an error also caps the score at 50.</text>",
            f'<line class="rule" x1="{_BAR_X}" y1="{_TOP}" x2="{_BAR_X}" y2="{bottom}"/>',
            *rows,
            f'<text class="muted" x="{_LABEL_X}" y="{bottom + 28}">{escape(note)}</text>',
            "</svg>",
            "",
        ]
    )
