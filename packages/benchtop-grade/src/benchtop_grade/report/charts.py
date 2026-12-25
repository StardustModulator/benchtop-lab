# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Inline SVG charts for the HTML report card: interval plots, stage funnels and the failure taxonomy.

Charts are plain SVG strings with no scripts, no external references and no colours of their own: every mark
carries a class (`s0`… for policy series, `grid`, `axis`, `muted`, `level-pass`…) that the report's style
sheet maps onto the design tokens, so one chart reads correctly in the light and the dark theme and in
print. Series differ by marker shape as well as colour (Okabe–Ito), so no chart relies on colour alone.
Each chart has a `<title>` and a `<desc>` that states the finding; the report also prints the numbers in a
table beside it. Axes always span the whole range of a rate (0 to 1), never a truncated one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from typing import TYPE_CHECKING, Final

from benchtop_grade.report._format import number, signed

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["Bar", "BarGroup", "Datum", "Legend", "bar_chart", "interval_chart"]

WIDTH: Final = 1000
ROW: Final = 26
HEADER: Final = 22
"""Height of a group's own label line when the group has several rows."""
GROUP_GAP: Final = 12
TOP: Final = 30
AXIS_SPACE: Final = 34
CHAR: Final = 12.0
"""Approximate advance of one character at the chart font size (Dune Rise is wide), for label columns."""
MAX_LABEL: Final = 340.0
"""Widest label column; a longer label is cut with an ellipsis."""
MARKERS: Final = ("circle", "square", "diamond", "triangle")
_EPSILON: Final = 1e-9


@dataclass(frozen=True)
class Datum:
    """One row of an interval chart: a point estimate and its interval.

    Attributes:
        group: The row group (a suite), labelled once on the left.
        series: Policy index (colour and marker); `name` labels it inside the group.
        name: Label of this row inside its group, e.g. the policy; `""` to show only the group.
        value: The point estimate.
        low: Interval lower bound.
        high: Interval upper bound; equal to `low` for a value with no interval (no whisker is drawn).
        text: The value as printed on the right, e.g. `0.90 [0.70, 0.97]`.
    """

    group: str
    series: int
    name: str
    value: float
    low: float
    high: float
    text: str


@dataclass(frozen=True)
class Bar:
    """One bar: its series, length as a fraction, optional interval whisker and the printed value."""

    series: int
    name: str
    value: float
    text: str
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class BarGroup:
    """A labelled group of bars (one per policy)."""

    label: str
    bars: tuple[Bar, ...]


@dataclass(frozen=True)
class Legend:
    """Series names shown above a chart with their markers; empty for a single series."""

    names: tuple[str, ...] = ()
    extra: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    """(kind, label) pairs explaining non-series marks: `interval`, `threshold`, `zero`."""


def _marker(series: int, x: float, y: float, size: float = 5.0) -> str:
    shape = MARKERS[series % len(MARKERS)]
    cls = f"mark s{series % 8}"
    if shape == "circle":
        return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}"/>'
    if shape == "square":
        s = size * 0.9
        return (
            f'<rect class="{cls}" x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s:.1f}" height="{2 * s:.1f}"/>'
        )
    if shape == "diamond":
        s = size * 1.25
        points = f"{x:.1f},{y - s:.1f} {x + s:.1f},{y:.1f} {x:.1f},{y + s:.1f} {x - s:.1f},{y:.1f}"
        return f'<polygon class="{cls}" points="{points}"/>'
    s = size * 1.2
    points = f"{x:.1f},{y - s:.1f} {x + s:.1f},{y + s * 0.8:.1f} {x - s:.1f},{y + s * 0.8:.1f}"
    return f'<polygon class="{cls}" points="{points}"/>'


def _svg(chart_id: str, height: float, title: str, desc: str, body: Sequence[str]) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {WIDTH} {math.ceil(height)}" role="img" '
        f'aria-labelledby="{chart_id}-t {chart_id}-d" preserveAspectRatio="xMinYMin meet">'
        f'<title id="{chart_id}-t">{escape(title)}</title><desc id="{chart_id}-d">{escape(desc)}</desc>'
        + "".join(body)
        + "</svg>"
    )


def _text(x: float, y: float, text: str, cls: str = "", anchor: str = "start") -> str:
    klass = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{klass}>{escape(text)}</text>'


def _legend(legend: Legend, x: float, y: float) -> list[str]:
    parts: list[str] = []
    cursor = x
    if len(legend.names) > 1:
        for series, name in enumerate(legend.names):
            parts.append(_marker(series, cursor + 5, y - 4))
            parts.append(_text(cursor + 14, y, name, "legend"))
            cursor += 26 + CHAR * len(name)
    for kind, label in legend.extra:
        if kind == "interval":
            parts.append(
                f'<path class="whisker" d="M{cursor:.1f} {y - 4:.1f}h18'
                f'M{cursor:.1f} {y - 8:.1f}v8M{cursor + 18:.1f} {y - 8:.1f}v8"/>'
            )
        elif kind == "threshold":
            parts.append(f'<path class="threshold level-pass" d="M{cursor + 9:.1f} {y - 11:.1f}v14"/>')
        else:
            parts.append(f'<path class="zero" d="M{cursor + 9:.1f} {y - 11:.1f}v14"/>')
        parts.append(_text(cursor + 24, y, label, "legend muted"))
        cursor += 40 + CHAR * len(label)
    return parts


def _label_width(single: Sequence[str], nested: Sequence[str]) -> float:
    """Width of the label column: single-row groups are labelled in it, nested rows indented by 12."""
    widths = [CHAR * len(label) for label in single] + [CHAR * len(name) + 12 for name in nested] + [48.0]
    return min(MAX_LABEL, max(widths) + 24)


def _group_label(rows: list[str], label: str, members: int, y: float, width: float = WIDTH) -> float:
    """Label a group: beside its row when it has one, on its own line above them when it has several.

    A label beside its row is cut to the label column with an ellipsis; the full text stays in a `<title>`.
    """
    if members == 1:
        room = max(int((width - 24) / CHAR), 4)
        if len(label) > room:
            short = escape(label[: room - 1]) + "…"
            rows.append(
                f'<text x="8" y="{y + ROW / 2 + 4:.1f}" text-anchor="start" class="label">'
                f"<title>{escape(label)}</title>{short}</text>"
            )
        else:
            rows.append(_text(8, y + ROW / 2 + 4, label, "label"))
        return y
    rows.append(_text(8, y + HEADER - 6, label, "label"))
    return y + HEADER


def _domain(data: Sequence[Datum], diverging: bool) -> tuple[float, float]:
    if not diverging:
        return 0.0, 1.0
    extent = max([abs(d.low) for d in data] + [abs(d.high) for d in data] + [0.25])
    half = min(1.0, math.ceil(extent * 4 - _EPSILON) / 4)
    return -half, half


def interval_chart(
    chart_id: str,
    data: Sequence[Datum],
    *,
    title: str,
    desc: str,
    axis_label: str,
    legend: Legend | None = None,
    diverging: bool = False,
    thresholds: dict[tuple[str, str], list[tuple[float, str, str]]] | None = None,
) -> str:
    """Draw point estimates with interval whiskers, one row per datum, grouped by `Datum.group`.

    Args:
        chart_id: A document-unique id prefix for the title and description.
        data: The rows, in display order; rows of one group must be adjacent.
        title: The chart's accessible title.
        desc: One or two sentences stating what the chart shows.
        axis_label: The x-axis label, with units.
        legend: Series names and mark explanations.
        diverging: Centre the axis on zero (for differences) instead of spanning 0 to 1.
        thresholds: (group, row name) → (value, level class, short label) threshold marks drawn across
            that row, e.g. a Pass threshold on the lower bound of the policy the criterion measures.

    Returns:
        The SVG markup.
    """
    groups = list(dict.fromkeys(d.group for d in data))
    sizes = {group: sum(d.group == group for d in data) for group in groups}
    label_w = _label_width([g for g in groups if sizes[g] == 1], [d.name for d in data if sizes[d.group] > 1])
    value_w = max([CHAR * len(d.text) for d in data] + [60.0]) + 12
    x0, x1 = label_w, WIDTH - value_w - 8
    lo, hi = _domain(data, diverging)

    def sx(value: float) -> float:
        return x0 + (min(max(value, lo), hi) - lo) / (hi - lo) * (x1 - x0)

    top = TOP if legend and (len(legend.names) > 1 or legend.extra) else 10
    y = float(top)
    rows: list[str] = []
    spans: dict[tuple[str, str], tuple[float, float]] = {}
    for index, group in enumerate(groups):
        if index:
            y += GROUP_GAP
        members = [d for d in data if d.group == group]
        y = _group_label(rows, group, len(members), y, label_w)
        for member in members:
            spans[group, member.name] = (y, y + ROW)
            mid = y + ROW / 2
            if len(members) > 1:
                rows.append(_text(20, mid + 4, member.name, "sublabel muted"))
            low, high = sx(member.low), sx(member.high)
            if member.low != member.high:  # a value with no interval (a prediction) is a mark alone
                rows.append(
                    f'<path class="whisker s{member.series % 8}" d="M{low:.1f} {mid:.1f}H{high:.1f}'
                    f'M{low:.1f} {mid - 5:.1f}v10M{high:.1f} {mid - 5:.1f}v10"/>'
                )
            rows.append(_marker(member.series, sx(member.value), mid))
            rows.append(_text(WIDTH - 8, mid + 4, member.text, "num", "end"))
            y += ROW
    bottom = y + 6
    grid: list[str] = []
    steps = round((hi - lo) / 0.25)
    for step in range(steps + 1):
        value = lo + 0.25 * step
        x = sx(value)
        zero = abs(value) < _EPSILON
        cls = "zero" if diverging and zero else "grid"
        grid.append(f'<path class="{cls}" d="M{x:.1f} {top - 4:.1f}V{bottom:.1f}"/>')
        tick = signed(value) if diverging else number(value)
        if diverging and zero:
            tick = "0"
        grid.append(_text(x, bottom + 16, tick, "tick num", "middle"))
    for key, marks in (thresholds or {}).items():
        if key not in spans:
            continue
        start, end = spans[key]
        for value, level, label in marks:
            x = sx(value)
            grid.append(f'<path class="threshold level-{level}" d="M{x:.1f} {start + 2:.1f}V{end - 2:.1f}"/>')
            grid.append(_text(x + 3, start + 9, label, f"thlabel level-{level}"))
    axis = [
        f'<path class="axis" d="M{x0:.1f} {bottom:.1f}H{x1:.1f}"/>',
        _text((x0 + x1) / 2, bottom + 32, axis_label, "axislabel muted", "middle"),
    ]
    head = _legend(legend, 8, 16) if legend else []
    return _svg(chart_id, bottom + AXIS_SPACE + 6, title, desc, [*head, *grid, *axis, *rows])


def bar_chart(
    chart_id: str,
    groups: Sequence[BarGroup],
    *,
    title: str,
    desc: str,
    axis_label: str,
    legend: Legend | None = None,
) -> str:
    """Draw horizontal bars on a 0–1 axis, grouped, with optional interval whiskers.

    Args:
        chart_id: A document-unique id prefix for the title and description.
        groups: Labelled groups of bars, in display order.
        title: The chart's accessible title.
        desc: One or two sentences stating what the chart shows.
        axis_label: The x-axis label, with units.
        legend: Series names and mark explanations.

    Returns:
        The SVG markup.
    """
    texts = [bar.text for group in groups for bar in group.bars]
    label_w = _label_width(
        [g.label for g in groups if len(g.bars) == 1],
        [bar.name for g in groups if len(g.bars) > 1 for bar in g.bars],
    )
    value_w = max([CHAR * len(t) for t in texts] + [60.0]) + 12
    x0, x1 = label_w, WIDTH - value_w - 8

    def sx(value: float) -> float:
        return x0 + min(max(value, 0.0), 1.0) * (x1 - x0)

    top = TOP if legend and (len(legend.names) > 1 or legend.extra) else 10
    y = float(top)
    rows: list[str] = []
    for index, group in enumerate(groups):
        if index:
            y += GROUP_GAP
        y = _group_label(rows, group.label, len(group.bars), y, label_w)
        for bar in group.bars:
            mid = y + ROW / 2
            if len(group.bars) > 1:
                rows.append(_text(20, mid + 4, bar.name, "sublabel muted"))
            width = max(sx(bar.value) - x0, 0.0)
            rows.append(
                f'<rect class="bar s{bar.series % 8}" x="{x0:.1f}" y="{mid - 8:.1f}" width="{width:.1f}" '
                'height="16" rx="2"/>'
            )
            if bar.low is not None and bar.high is not None:
                low, high = sx(bar.low), sx(bar.high)
                rows.append(
                    f'<path class="whisker ink" d="M{low:.1f} {mid:.1f}H{high:.1f}'
                    f'M{low:.1f} {mid - 5:.1f}v10M{high:.1f} {mid - 5:.1f}v10"/>'
                )
            rows.append(_text(WIDTH - 8, mid + 4, bar.text, "num", "end"))
            y += ROW
    bottom = y + 6
    grid = []
    for step in range(5):
        value = step / 4
        x = sx(value)
        grid.append(f'<path class="grid" d="M{x:.1f} {top - 4:.1f}V{bottom:.1f}"/>')
        grid.append(_text(x, bottom + 16, number(value), "tick num", "middle"))
    axis = [
        f'<path class="axis" d="M{x0:.1f} {bottom:.1f}H{x1:.1f}"/>',
        _text((x0 + x1) / 2, bottom + 32, axis_label, "axislabel muted", "middle"),
    ]
    head = _legend(legend, 8, 16) if legend else []
    return _svg(chart_id, bottom + AXIS_SPACE + 6, title, desc, [*head, *grid, *rows, *axis])
