# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The zone heatmap of a real evaluation: success per grid-mat zone, as a self-contained SVG.

The mat is drawn from above with the robot's base at the bottom edge, so row `A` (nearest the robot) is
the bottom row and column `1` (the robot's left) the left column, as on the printed mat. Each zone is a card:
its id and success rate on a header strip, and below it the count (`2/2`) on a fill from the colour-blind-safe
cividis scale (light yellow at 0% to deep navy at 100%). The count is written in every cell, so the colour is
never the only cue, and its ink (charcoal or paper) is whichever contrasts more with the fill: at least 3.8:1,
above WCAG's 3:1 for text this large. Zones without trials are hatched and say "not tested".

Like the doctor's figures, the SVG paints its own background with the docs-site tokens (ADR-025) and has a
dark variant under `prefers-color-scheme`; the data fills are the same in both. A `<title>` and a `<desc>`
listing every zone serve screen readers.
"""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Final

from benchtop_real.evaluation.protocol import ZONES

if TYPE_CHECKING:
    from benchtop_real.evaluation.models import RealEvalLog, ZoneCell

__all__ = ["CIVIDIS", "HEATMAP_FILE", "contrast", "fill_for", "ink_for", "zone_heatmap"]

HEATMAP_FILE: Final = "zone-heatmap.svg"
"""File name of the heatmap, beside `real-eval.json`."""

CIVIDIS: Final[tuple[str, ...]] = ("#FFEA46", "#BCAF6F", "#7C7B78", "#414D6B", "#00204D")
"""Five evenly spaced cividis colours from 0% to 100% success (reversed: more success is darker)."""

_INK_DARK: Final = "#1F1F1F"  # --color-text (light)
_INK_LIGHT: Final = "#F2F1EC"  # --color-text (dark)
_ID: Final = "zone-heatmap"

_WIDTH: Final = 560
_GRID_X: Final = 76
_GRID_Y: Final = 84
_CELL_W: Final = 140
_CELL_H: Final = 96
_GAP: Final = 8
_HEADER: Final = 26
_GRID_W: Final = 3 * _CELL_W + 2 * _GAP
_GRID_H: Final = 3 * _CELL_H + 2 * _GAP
_ROW_NAMES: Final = ("near", "middle", "far")
_COLUMN_NAMES: Final = ("left", "centre", "right")

_STYLE: Final = """
  .bg { fill: #F2F1EC; }
  .card { fill: #E6E2DA; stroke: #7E7B74; stroke-width: 1; }
  .hatch { stroke: #C5C4C0; stroke-width: 1; }
  .rule { stroke: #7E7B74; stroke-width: 1; fill: none; }
  .base { fill: #E6E2DA; stroke: #7E7B74; stroke-width: 1; }
  text { font-family: Geist, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         font-size: 13px; fill: #1F1F1F; font-variant-numeric: tabular-nums lining-nums; }
  .title { font-size: 16px; font-weight: 600; }
  .muted { fill: #4F4E4A; }
  .mono { font-family: "Geist Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  .label { font-family: "Geist Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 11px;
           letter-spacing: 0.08em; text-transform: uppercase; fill: #4F4E4A; }
  .count { font-family: "Geist Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 26px;
           font-weight: 600; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #1F1F1F; }
    .card, .base { fill: #272725; stroke: #82817D; }
    .hatch { stroke: #393939; }
    .rule { stroke: #82817D; }
    text { fill: #F2F1EC; }
    .muted, .label { fill: #C5C4C0; }
  }
"""


def _rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _luminance(colour: str) -> float:
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4  # noqa: PLR2004 (sRGB)

    r, g, b = (channel(value) for value in _rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(first: str, second: str) -> float:
    """WCAG 2 contrast ratio of two `#RRGGBB` colours (1 to 21)."""
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def fill_for(rate: float) -> str:
    """The cividis fill of a success rate in [0, 1], interpolated between the `CIVIDIS` anchors."""
    position = min(max(rate, 0.0), 1.0) * (len(CIVIDIS) - 1)
    below = min(int(position), len(CIVIDIS) - 2)
    t = position - below
    start, end = _rgb(CIVIDIS[below]), _rgb(CIVIDIS[below + 1])
    r, g, b = (round(a + (z - a) * t) for a, z in zip(start, end, strict=True))
    return f"#{r:02X}{g:02X}{b:02X}"


def ink_for(fill: str) -> str:
    """Charcoal or paper ink, whichever contrasts more with `fill`."""
    return _INK_DARK if contrast(fill, _INK_DARK) >= contrast(fill, _INK_LIGHT) else _INK_LIGHT


def _percent(rate: float) -> str:
    return f"{rate * 100:.0f}%"


def _cell(x: int, y: int, zone_id: str, cell: ZoneCell) -> list[str]:
    body_y = y + _HEADER
    body_h = _CELL_H - _HEADER
    middle = x + _CELL_W / 2
    parts = [
        f'<rect class="card" x="{x}" y="{y}" width="{_CELL_W}" height="{_CELL_H}" rx="4"/>',
        f'<text class="mono" x="{x + 10}" y="{y + 18}">{zone_id}</text>',
    ]
    rate = cell.rate
    if rate is None:
        clip = f"{_ID}-{zone_id}"
        parts += [
            f'<clipPath id="{clip}"><rect x="{x + 1}" y="{body_y}" width="{_CELL_W - 2}" '
            f'height="{body_h - 1}"/></clipPath>',
            f'<g clip-path="url(#{clip})">'
            + "".join(
                f'<line class="hatch" x1="{x + k}" y1="{body_y + body_h}" '
                f'x2="{x + k + body_h}" y2="{body_y}"/>'
                for k in range(-body_h, _CELL_W, 10)
            )
            + "</g>",
            f'<text class="muted" x="{x + _CELL_W - 10}" y="{y + 18}" text-anchor="end">–</text>',
            f'<text class="muted" x="{middle}" y="{body_y + body_h / 2 + 5}" '
            'text-anchor="middle">not tested</text>',
        ]
        return parts
    fill = fill_for(rate)
    parts += [
        f'<text class="muted mono" x="{x + _CELL_W - 10}" y="{y + 18}" '
        f'text-anchor="end">{_percent(rate)}</text>',
        f'<rect x="{x}" y="{body_y}" width="{_CELL_W}" height="{body_h}" fill="{fill}"/>',
        f'<rect class="rule" x="{x}" y="{y}" width="{_CELL_W}" height="{_CELL_H}" rx="4"/>',
        f'<text class="count" x="{middle}" y="{body_y + body_h / 2 + 9}" text-anchor="middle" '
        f'style="fill: {ink_for(fill)}">{cell.successes}/{cell.trials}</text>',
    ]
    return parts


def _legend(y: int) -> list[str]:
    stops = "".join(
        f'<stop offset="{k / (len(CIVIDIS) - 1):.2f}" stop-color="{colour}"/>'
        for k, colour in enumerate(CIVIDIS)
    )
    x, width = _GRID_X, 220
    swatch = x + width + 48
    return [
        f'<linearGradient id="{_ID}-scale" x1="0" x2="1" y1="0" y2="0">{stops}</linearGradient>',
        f'<text class="label" x="{x}" y="{y}">Success rate in the zone</text>',
        f'<rect x="{x}" y="{y + 8}" width="{width}" height="12" fill="url(#{_ID}-scale)"/>',
        f'<rect class="rule" x="{x}" y="{y + 8}" width="{width}" height="12"/>',
        f'<text class="muted mono" x="{x}" y="{y + 36}">0%</text>',
        f'<text class="muted mono" x="{x + width / 2}" y="{y + 36}" text-anchor="middle">50%</text>',
        f'<text class="muted mono" x="{x + width}" y="{y + 36}" text-anchor="end">100%</text>',
        f'<rect class="card" x="{swatch}" y="{y + 8}" width="20" height="12"/>',
        f'<line class="rule" x1="{swatch}" y1="{y + 20}" x2="{swatch + 12}" y2="{y + 8}"/>',
        f'<line class="rule" x1="{swatch + 8}" y1="{y + 20}" x2="{swatch + 20}" y2="{y + 8}"/>',
        f'<text class="muted" x="{swatch + 28}" y="{y + 19}">not tested</text>',
    ]


def _headline(log: RealEvalLog) -> str:
    summary = log.summary
    if summary.n == 0:
        return "No trials yet."
    planned = "" if log.complete else f" (of {log.protocol.trials} planned)"
    interval = (
        f"; 95% interval {_percent(summary.lb95)}–{_percent(summary.ub95)}"
        if summary.lb95 is not None and summary.ub95 is not None
        else ""
    )
    return f"{summary.successes} of {summary.n} trials succeeded{planned}{interval}."


def zone_heatmap(log: RealEvalLog) -> str:
    """Draw the success of each zone of the grid mat.

    Args:
        log: The evaluation log (complete or not).

    Returns:
        The SVG document as text (deterministic for a given log).
    """
    cells = log.summary.zone_map
    parts: list[str] = []
    for item in ZONES:
        x = _GRID_X + item.column * (_CELL_W + _GAP)
        y = _GRID_Y + (2 - item.row) * (_CELL_H + _GAP)
        parts += _cell(x, y, item.id, cells[item.id])
    grid_bottom = _GRID_Y + _GRID_H
    for row, name in enumerate(_ROW_NAMES):
        label_y = _GRID_Y + (2 - row) * (_CELL_H + _GAP) + _CELL_H // 2 + 4
        parts.append(f'<text class="label" x="{_GRID_X - 12}" y="{label_y}" text-anchor="end">{name}</text>')
    for column, name in enumerate(_COLUMN_NAMES):
        label_x = _GRID_X + column * (_CELL_W + _GAP) + _CELL_W // 2
        parts.append(
            f'<text class="label" x="{label_x}" y="{grid_bottom + 20}" text-anchor="middle">{name}</text>'
        )
    centre = _GRID_X + _GRID_W / 2
    base_y = grid_bottom + 32
    parts += [
        f'<rect class="base" x="{centre - 70}" y="{base_y}" width="140" height="26" rx="13"/>',
        f'<text x="{centre}" y="{base_y + 18}" text-anchor="middle">Robot base</text>',
    ]
    legend_y = base_y + 58
    parts += _legend(legend_y)
    note_y = legend_y + 64
    parts.append(
        f'<text class="muted" x="{_GRID_X}" y="{note_y}">Each zone has only a few trials: judge the run by '
        "its overall interval,</text>"
    )
    parts.append(f'<text class="muted" x="{_GRID_X}" y="{note_y + 18}">and a zone by where it fails.</text>')
    height = note_y + 36
    title = "Success by zone of the grid mat"
    headline = _headline(log)
    description = "; ".join(
        f"{item.id} {item.name}: "
        + (
            "not tested"
            if cells[item.id].trials == 0
            else f"{cells[item.id].successes} of {cells[item.id].trials} succeeded"
        )
        for item in ZONES
    )
    header = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {height}" width="{_WIDTH}" '
        f'height="{height}" role="img" aria-labelledby="{_ID}-title {_ID}-desc">',
        f'<title id="{_ID}-title">{escape(title)}</title>',
        f'<desc id="{_ID}-desc">{escape(headline)} Seen from above, robot base at the bottom. '
        f"{escape(description)}.</desc>",
        f"<style>{_STYLE}</style>",
        f'<rect class="bg" x="0" y="0" width="{_WIDTH}" height="{height}"/>',
        f'<text class="title" x="{_GRID_X}" y="32">{escape(title)}</text>',
        f'<text class="muted" x="{_GRID_X}" y="54">{escape(headline)}</text>',
    ]
    return "\n".join([*header, *parts, "</svg>"]) + "\n"
