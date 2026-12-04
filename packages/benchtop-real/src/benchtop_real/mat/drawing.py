# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A tiny vector drawing model in millimetres, rendered to SVG (`svg.py`) and PDF (`pdf.py`).

Coordinates are page millimetres with `y` pointing down, as in SVG. A `View` places a group of items with an
offset and a clip rectangle, which is how one mat canvas is cut into the sheets of a tiled print. Text has a
font role rather than a family: `display` (Instrument Serif in SVG, Times in PDF), `sans` (Geist, Helvetica)
or `mono` (Geist Mono, Courier). PDF renders without embedding fonts, so text anchored at its middle or end
must be `mono`, whose advance width is known exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Literal

__all__ = [
    "COLOURS",
    "MONO_ADVANCE",
    "Box",
    "Circle",
    "Group",
    "Item",
    "Line",
    "Rect",
    "Sheet",
    "Text",
    "View",
    "mono_width",
]

COLOURS: Final[dict[str, str]] = {
    "ink": "#1F1F1F",  # --color-text (light)
    "muted": "#4F4E4A",  # --color-text-muted (light)
    "subtle": "#67645F",  # --color-text-subtle (light)
    "rule": "#7E7B74",  # --color-border-strong (light)
    "accent": "#3B4FD4",  # --color-accent (light)
    "paper": "#FFFFFF",  # the sheet itself: printers lay no ink on white
    "marker": "#000000",  # fiducials are read by cameras: full black for the sharpest edge
}
"""The mat's colours: the docs tokens for ink, pure black for machine-read markers, white for paper."""

Colour = Literal["ink", "muted", "subtle", "rule", "accent", "paper", "marker"]
Font = Literal["display", "sans", "mono"]
Anchor = Literal["start", "middle", "end"]

MONO_ADVANCE: Final = 0.6
"""Advance width of every glyph of a monospaced font (Courier, Geist Mono), in ems."""


def mono_width(text: str, size: float, tracking: float = 0.0) -> float:
    """Width of `text` set in the mono role, in the units of `size`.

    Args:
        text: The text.
        size: Font size (em height).
        tracking: Extra space after each glyph, in ems.

    Returns:
        The advance width of the whole run (tracking after the last glyph excluded).
    """
    if not text:
        return 0.0
    return len(text) * size * (MONO_ADVANCE + tracking) - size * tracking


@dataclass(frozen=True)
class Box:
    """An axis-aligned rectangle: top-left corner, width and height."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class Line:
    """A straight stroke from `(x1, y1)` to `(x2, y2)`."""

    x1: float
    y1: float
    x2: float
    y2: float
    width: float = 0.3
    colour: Colour = "ink"
    dash: tuple[float, ...] = ()


@dataclass(frozen=True)
class Rect:
    """A rectangle, filled, stroked or both."""

    box: Box
    fill: Colour | None = None
    stroke: Colour | None = None
    width: float = 0.3
    dash: tuple[float, ...] = ()


@dataclass(frozen=True)
class Circle:
    """A circle outline (or disc when `fill` is set)."""

    cx: float
    cy: float
    r: float
    stroke: Colour | None = "ink"
    width: float = 0.3
    fill: Colour | None = None


@dataclass(frozen=True)
class Text:
    """One line of text whose baseline starts, centres or ends at `(x, y)`.

    Attributes:
        rotate: Degrees clockwise on the page; 0, 90 or −90.
        tracking: Letter spacing in ems (eyebrow labels use 0.08).
    """

    x: float
    y: float
    text: str
    size: float
    font: Font = "sans"
    bold: bool = False
    anchor: Anchor = "start"
    colour: Colour = "ink"
    rotate: Literal[0, 90, -90] = 0
    tracking: float = 0.0


@dataclass(frozen=True)
class Group:
    """Items that belong together; SVG keeps them as one `<g>` with an id, a title and `data-*` attributes."""

    items: tuple[Item, ...]
    id: str = ""
    title: str = ""
    data: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class View:
    """Items drawn shifted by `(dx, dy)` and clipped to `clip` (in the items' own coordinates)."""

    items: tuple[Item, ...]
    dx: float
    dy: float
    clip: Box


Item = Line | Rect | Circle | Text | Group | View


@dataclass(frozen=True)
class Sheet:
    """One printed page.

    Attributes:
        width: Page width, mm.
        height: Page height, mm.
        items: What is drawn on it, in page millimetres.
        title: Document title (SVG `<title>`, PDF `/Title`).
        description: What the page shows, for screen readers (SVG `<desc>`).
        number: 1-based page number within its print.
        count: Pages in the print.
        meta: Extra `data-*` attributes of the SVG root, e.g. `(("mat", MAT_ID), ("paper", "a3"))`.
    """

    width: float
    height: float
    items: tuple[Item, ...]
    title: str
    description: str
    number: int = 1
    count: int = 1
    meta: tuple[tuple[str, str], ...] = field(default=())
