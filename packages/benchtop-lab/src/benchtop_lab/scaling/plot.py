# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`outputs/scaling.svg`: practice success against the number of demonstrations, with predictions.

A standalone SVG (it is opened on its own, not inside the report card), so it carries its own small style
sheet with the design tokens of the report card in light and dark (`prefers-color-scheme`), and no scripts,
fonts or external references. It has a `viewBox` and scales between 560 and 760 px wide (narrower windows
scroll rather than shrink the 13px labels below legibility). The x axis is logarithmic, so each doubling of
the data is the same step; the y axis spans the whole range of a rate.
Measured points are blue circles with their 95% Wilson interval, labelled with the count above the interval;
predictions are orange diamonds beside them, labelled with the predicted count. Labels have a halo of the
background colour, so a line passing behind one never runs through its digits. The two differ by shape and
line style as well as colour, every point is labelled, and `<title>`/`<desc>` state the numbers for screen
readers.
"""

from __future__ import annotations

import math
from html import escape
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from benchtop_lab.scaling.record import ScalingRecord, ScalingRun

__all__ = ["scaling_svg"]

WIDTH: Final = 760
HEIGHT: Final = 460
LEFT: Final = 78
RIGHT: Final = 28
TOP: Final = 132
BOTTOM: Final = 72
OFFSET: Final = 14.0
"""Horizontal gap between a measured point and its prediction, in SVG units: the circle's radius (5.5) plus
the diamond's half-width (6.5) and a little air, so equal values never overlap."""
LEGEND_CHAR: Final = 8.0
"""A generous width per character of 13px legend text, in SVG units (Geist needs about 7)."""

_STYLE: Final = """
svg{width:100%;min-width:560px;max-width:760px;height:auto;--bg:#F2F1EC;--text:#1F1F1F;--muted:#4F4E4A;--border:#C5C4C0;--strong:#7E7B74;--s0:#0072B2;--s1:#E69F00}
@media (prefers-color-scheme:dark){svg{--bg:#1F1F1F;--text:#F2F1EC;--muted:#C5C4C0;--border:#393939;
--strong:#82817D;--s0:#56B4E9;--s1:#E69F00}}
.bg{fill:var(--bg)}
text{font-family:"Geist","Geist Fallback",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-size:14px;
fill:var(--text)}
.title{font-family:"Instrument Serif","Iowan Old Style",Charter,Georgia,serif;font-size:26px}
.eyebrow,.num,.tick{font-family:"Geist Mono",ui-monospace,"SF Mono",Menlo,Consolas,monospace;
font-variant-numeric:tabular-nums}
.num{paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}
.eyebrow{font-size:12px;letter-spacing:.08em;fill:var(--muted)}
.tick,.muted,.note{fill:var(--muted)}
.tick{font-size:13px}.note{font-size:13px}
.grid{stroke:var(--border);stroke-width:1}
.axis{stroke:var(--strong);stroke-width:1}
.whisker{fill:none;stroke:var(--text);stroke-width:1.5;stroke-linecap:round}
.measured-line{fill:none;stroke:var(--s0);stroke-width:2}
.predicted-line{fill:none;stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 4}
.measured{fill:var(--s0);stroke:var(--text);stroke-width:1.25}
.predicted{fill:var(--s1);stroke:var(--text);stroke-width:1.25}
"""


def _text(x: float, y: float, text: str, cls: str = "", anchor: str = "start") -> str:
    klass = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{klass}>{escape(text)}</text>'


def _diamond(x: float, y: float, size: float = 6.5) -> str:
    points = f"{x:.1f},{y - size:.1f} {x + size:.1f},{y:.1f} {x:.1f},{y + size:.1f} {x - size:.1f},{y:.1f}"
    return f'<polygon class="predicted" points="{points}"/>'


def _sentence(run: ScalingRun) -> str:
    text = f"{run.demonstrations} demonstrations: {run.successes} of {run.episodes}"
    text += f" (95% interval {run.low:.2f} to {run.high:.2f})"
    if run.prediction is not None:
        text += f", predicted {run.prediction}"
    return text


def scaling_svg(record: ScalingRecord) -> str:
    """Draw the record as an SVG document.

    Args:
        record: The scaling record; an empty record draws the axes and says that nothing ran yet.

    Returns:
        The SVG markup, starting with the `<svg>` element.
    """
    runs = record.runs
    sizes = [run.demonstrations for run in runs] or [25, 100]
    lo, hi = math.log2(min(sizes)) - 0.45, math.log2(max(sizes)) + 0.45
    x0, x1, y0, y1 = LEFT, WIDTH - RIGHT, HEIGHT - BOTTOM, TOP

    def sx(size: float) -> float:
        return x0 + (math.log2(size) - lo) / (hi - lo) * (x1 - x0)

    def sy(rate: float) -> float:
        return y0 - rate * (y0 - y1)

    episodes = runs[0].episodes if runs else 30
    desc = "; ".join(_sentence(run) for run in runs) + "." if runs else "No size has been graded yet."
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'role="img" aria-labelledby="scaling-t scaling-d">',
        '<title id="scaling-t">Practice success against the number of demonstrations</title>',
        f'<desc id="scaling-d">{escape(desc)}</desc>',
        f"<style>{_STYLE.strip()}</style>",
        f'<rect class="bg" width="{WIDTH}" height="{HEIGHT}"/>',
        _text(LEFT, 30, "P3 · SCALING EXPERIMENT", "eyebrow"),
        _text(LEFT, 60, "Practice success against demonstrations", "title"),
        _text(LEFT, 84, f"The chapter 2 MLP recipe on {episodes} practice seeds per size.", "note"),
    ]
    legend_y = 108
    lx = LEFT
    measured_label = "measured, 95% interval"
    # Spaced by characters, not by Geist's metrics, so a wider fallback font cannot run into the diamond.
    px = lx + 20 + len(measured_label) * LEGEND_CHAR + 24
    parts += [
        f'<path class="whisker" d="M{lx - 4:.1f} {legend_y - 12}h8M{lx:.1f} {legend_y - 12}v16'
        f'M{lx - 4:.1f} {legend_y + 4}h8"/>',
        f'<circle class="measured" cx="{lx:.1f}" cy="{legend_y - 4}" r="5.5"/>',
        _text(lx + 14, legend_y, measured_label, "note"),
        _diamond(px, legend_y - 4, 5.5),
        _text(px + 11, legend_y, "predicted", "note"),
    ]
    for step in range(5):
        rate = step / 4
        y = sy(rate)
        parts.append(f'<path class="grid" d="M{x0:.1f} {y:.1f}H{x1:.1f}"/>')
        parts.append(_text(x0 - 10, y + 4.5, f"{rate:.2f}", "tick", "end"))
    parts.append(f'<path class="axis" d="M{x0:.1f} {y0:.1f}H{x1:.1f}"/>')
    for size in sizes:
        x = sx(size)
        parts.append(f'<path class="axis" d="M{x:.1f} {y0:.1f}v5"/>')
        parts.append(_text(x, y0 + 22, f"{size:,}", "tick", "middle"))
    parts.append(
        _text((x0 + x1) / 2, y0 + 50, "Demonstrations in the training set (log scale)", "muted", "middle")
    )
    parts.append(
        f'<text class="muted" transform="translate(20 {(y0 + y1) / 2:.1f}) rotate(-90)" '
        'text-anchor="middle">Practice success rate</text>'
    )
    if not runs:
        parts.append(_text((x0 + x1) / 2, (y0 + y1) / 2, "No size has been graded yet.", "muted", "middle"))
    predicted = [run for run in runs if run.prediction is not None]
    if len(predicted) > 1:
        path = " ".join(
            f"{'M' if index == 0 else 'L'}{sx(run.demonstrations) + OFFSET:.1f} "
            f"{sy((run.prediction or 0) / run.episodes):.1f}"
            for index, run in enumerate(predicted)
        )
        parts.append(f'<path class="predicted-line" d="{path}"/>')
    if len(runs) > 1:
        path = " ".join(
            f"{'M' if index == 0 else 'L'}{sx(run.demonstrations):.1f} {sy(run.rate):.1f}"
            for index, run in enumerate(runs)
        )
        parts.append(f'<path class="measured-line" d="{path}"/>')
    for run in runs:
        x = sx(run.demonstrations)
        low, high = sy(run.low), sy(run.high)
        parts.append(
            f'<path class="whisker" d="M{x:.1f} {low:.1f}V{high:.1f}M{x - 5:.1f} {low:.1f}h10'
            f'M{x - 5:.1f} {high:.1f}h10"/>'
        )
        parts.append(f'<circle class="measured" cx="{x:.1f}" cy="{sy(run.rate):.1f}" r="5.5"/>')
        parts.append(_text(x, high - 9, f"{run.successes}/{run.episodes}", "num", "middle"))
        if run.prediction is not None:
            y = sy(run.prediction / run.episodes)
            parts.append(_diamond(x + OFFSET, y))
            parts.append(_text(x + OFFSET + 10, y + 4.5, f"{run.prediction}", "num muted"))
    parts.append("</svg>")
    return "".join(parts) + "\n"
