# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw the grid mat on its 250 × 358 mm canvas: header, grid and zones, markers, base edge, notes and ruler.

Canvas coordinates are millimetres with `y` down; a point `(x, y)` of the base frame (`geometry.py`) lands at
`(CANVAS_X0 - y, CANVAS_Y0 - x)`, so the robot's base is at the bottom and its left on the left. The canvas is
the same for every paper; `layout.py` places it on sheets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_real.mat.aruco import marker_cells
from benchtop_real.mat.drawing import Box, Circle, Group, Item, Line, Rect, Text, mono_width
from benchtop_real.mat.geometry import (
    BASE_FRONT_MM,
    BASE_HALF_WIDTH_MM,
    CUBE_MM,
    FIDUCIAL_DICTIONARY,
    FIDUCIAL_MM,
    FIDUCIALS,
    GRID_FAR_MM,
    GRID_HALF_WIDTH_MM,
    GRID_MM,
    GRID_NEAR_MM,
    MAT_ID,
    RULER_MM,
    TOUCH_POINTS,
    ZONE_MM,
    zone_spots,
)

if TYPE_CHECKING:
    from benchtop_real.mat.drawing import Anchor, Colour

__all__ = ["CANVAS_HEIGHT", "CANVAS_WIDTH", "CANVAS_X0", "CANVAS_Y0", "canvas_items", "to_canvas"]

CANVAS_WIDTH: Final = 250.0
CANVAS_HEIGHT: Final = 358.0
CANVAS_X0: Final = CANVAS_WIDTH / 2
"""Canvas `x` of the arm's centreline (`y = 0`)."""
CANVAS_Y0: Final = 372.0
"""Canvas `y` of the base frame's origin (`x = 0`), below the canvas: only the base's front is drawn."""

_BASE_DRAWN_TO_MM: Final = 40.0  # base-frame x where the dashed outline of the base stops
_ZONE_LINE: Final = 0.35
_KEY_CROSS, _KEY_TICKS, _KEY_RING = 0, 1, 2  # rows of the key, each with its own icon
_BORDER_LINE: Final = 0.7
_LABEL: Final = 2.5  # mm: labels, eyebrows and the footer (about 7 pt)
_NOTE: Final = 2.8  # mm: setup steps and the key (8 pt)
_NOTE_LEADING: Final = 4.2


def to_canvas(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Canvas position of a point of the base frame (`x` forward, `y` left)."""
    return CANVAS_X0 - y_mm, CANVAS_Y0 - x_mm


def _eyebrow(x: float, y: float, text: str, *, anchor: Anchor = "start", colour: Colour = "muted") -> Text:
    return Text(x, y, text.upper(), _LABEL, font="mono", anchor=anchor, colour=colour, tracking=0.08)


def _header(paper_label: str) -> list[Item]:
    return [
        _eyebrow(0, 6, "Benchtop Lab · real evaluation"),
        Text(0, 19, "Grid mat", 11.0, font="display"),
        Text(0, 26, MAT_ID, 3.0, font="mono", colour="muted"),
        _eyebrow(CANVAS_WIDTH, 6, "3 × 3 zones of 60 mm", anchor="end"),
        _eyebrow(CANVAS_WIDTH, 11, f"Print at 100 % on {paper_label}", anchor="end", colour="ink"),
        _eyebrow(CANVAS_WIDTH, 16, "Robot base at the bottom edge", anchor="end"),
    ]


def _zone(spot_id: str, name: str, x_mm: float, y_mm: float) -> Group:
    cx, cy = to_canvas(x_mm, y_mm)
    left, top = cx - ZONE_MM / 2, cy - ZONE_MM / 2
    half, arm, tick = CUBE_MM / 2, 7.0, 4.0
    items: list[Item] = [
        Text(left + 3.2, top + 7.4, spot_id, 5.6, font="mono", bold=True),
        Text(left + 3.2, top + 11.8, name.upper(), _LABEL, font="mono", colour="muted", tracking=0.08),
        Line(cx - arm, cy, cx + arm, cy, width=0.35),
        Line(cx, cy - arm, cx, cy + arm, width=0.35),
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            corner_x, corner_y = cx + sx * half, cy + sy * half
            items.append(Line(corner_x, corner_y, corner_x - sx * tick, corner_y, width=0.25, colour="rule"))
            items.append(Line(corner_x, corner_y, corner_x, corner_y - sy * tick, width=0.25, colour="rule"))
    return Group(
        tuple(items),
        id=f"zone-{spot_id}",
        title=f"Zone {spot_id} ({name}): centre {x_mm:g} mm forward, {y_mm:g} mm left of the base",
        data=(("zone", spot_id), ("x-mm", f"{x_mm:g}"), ("y-mm", f"{y_mm:g}")),
    )


def _grid() -> list[Item]:
    left, top = to_canvas(GRID_FAR_MM, GRID_HALF_WIDTH_MM)
    lines: list[Item] = []
    for k in (1, 2):
        lines.append(Line(left + k * ZONE_MM, top, left + k * ZONE_MM, top + GRID_MM, width=_ZONE_LINE))
        lines.append(Line(left, top + k * ZONE_MM, left + GRID_MM, top + k * ZONE_MM, width=_ZONE_LINE))
    lines.append(
        Group(
            (Rect(Box(left, top, GRID_MM, GRID_MM), stroke="ink", width=_BORDER_LINE),),
            id="grid",
            title=f"The 3 × 3 grid, {GRID_MM:g} × {GRID_MM:g} mm",
            data=(("x-mm", f"{GRID_NEAR_MM:g} {GRID_FAR_MM:g}"), ("size-mm", f"{GRID_MM:g}")),
        )
    )
    zones = [_zone(s.id, s.name, s.x_mm, s.y_mm) for s in zone_spots()]
    rows = [
        Text(
            left - 7,
            to_canvas(GRID_NEAR_MM + (r + 0.5) * ZONE_MM, 0)[1] + 1.5,
            "ABC"[r],
            4.2,
            "mono",
            True,
            "middle",
        )
        for r in range(3)
    ]
    columns = [
        Text(left + (c + 0.5) * ZONE_MM, top + GRID_MM + 7, str(c + 1), 4.2, "mono", True, "middle")
        for c in range(3)
    ]
    return [*lines, *zones, *rows, *columns]


def _dimensions() -> list[Item]:
    left, top = to_canvas(GRID_FAR_MM, GRID_HALF_WIDTH_MM)
    right, bottom = left + GRID_MM, top + GRID_MM
    y, x = top - 6, right + 6
    label = f"{GRID_MM:g} mm"
    return [
        Line(left, y, right, y, width=0.25, colour="muted"),
        Line(left, y - 2, left, y + 2, width=0.25, colour="muted"),
        Line(right, y - 2, right, y + 2, width=0.25, colour="muted"),
        Text(left + GRID_MM / 2, y - 1.5, label, 2.6, "mono", anchor="middle", colour="muted"),
        Line(x, top, x, bottom, width=0.25, colour="muted"),
        Line(x - 2, top, x + 2, top, width=0.25, colour="muted"),
        Line(x - 2, bottom, x + 2, bottom, width=0.25, colour="muted"),
        Text(x + 1.5, top + GRID_MM / 2, label, 2.6, "mono", anchor="middle", colour="muted", rotate=90),
    ]


def _fiducials() -> list[Item]:
    cell = FIDUCIAL_MM / 6
    out: list[Item] = []
    for fid in FIDUCIALS:
        cx, cy = to_canvas(fid.x_mm, fid.y_mm)
        left, top = cx - FIDUCIAL_MM / 2, cy - FIDUCIAL_MM / 2
        cells: list[Item] = []
        for r, row in enumerate(marker_cells(fid.id)):
            c = 0
            while c < len(row):  # merge runs of black cells into one rectangle per run, so no hairline seams
                if row[c]:
                    start = c
                    while c < len(row) and row[c]:
                        c += 1
                    cells.append(
                        Rect(Box(left + start * cell, top + r * cell, (c - start) * cell, cell), "marker")
                    )
                else:
                    c += 1
        label_y = top - 1.6 if fid.x_mm > GRID_FAR_MM else top + FIDUCIAL_MM + 3.4
        cells.append(Text(cx, label_y, f"ArUco {fid.id}", _LABEL, "mono", anchor="middle", colour="muted"))
        out.append(
            Group(
                tuple(cells),
                id=f"fiducial-{fid.id}",
                title=(
                    f"ArUco marker {fid.id} ({FIDUCIAL_DICTIONARY}), {FIDUCIAL_MM:g} mm, "
                    f"beyond the {fid.corner} corner of the grid"
                ),
                data=(
                    ("marker", str(fid.id)),
                    ("x-mm", f"{fid.x_mm:g}"),
                    ("y-mm", f"{fid.y_mm:g}"),
                    ("size-mm", f"{FIDUCIAL_MM:g}"),
                ),
            )
        )
    return out


def _touch_points() -> list[Item]:
    out: list[Item] = []
    for point in TOUCH_POINTS:
        cx, cy = to_canvas(point.x_mm, point.y_mm)
        out.append(
            Group(
                (
                    Circle(cx, cy, 3.5, stroke="accent", width=0.45),
                    Text(cx + 4.4, cy - 3.0, point.id, 3.0, "mono", True, colour="accent"),
                ),
                id=f"touch-{point.id}",
                title=f"Touch point {point.id}: {point.x_mm:g} mm forward, {point.y_mm:g} mm left of the "
                "base",
                data=(("x-mm", f"{point.x_mm:g}"), ("y-mm", f"{point.y_mm:g}")),
            )
        )
    return out


def _base() -> list[Item]:
    front_y = to_canvas(BASE_FRONT_MM, 0)[1]
    back_y = to_canvas(_BASE_DRAWN_TO_MM, 0)[1]
    left, right = CANVAS_X0 - BASE_HALF_WIDTH_MM, CANVAS_X0 + BASE_HALF_WIDTH_MM
    bracket = 8.0
    items: list[Item] = [
        Line(left, front_y, right, front_y, width=_BORDER_LINE),
        Line(left, front_y, left, front_y + bracket, width=_BORDER_LINE),
        Line(right, front_y, right, front_y + bracket, width=_BORDER_LINE),
        Line(left, front_y + bracket, left, back_y, width=0.3, colour="rule", dash=(1.5, 1.2)),
        Line(right, front_y + bracket, right, back_y, width=0.3, colour="rule", dash=(1.5, 1.2)),
        Line(CANVAS_X0, front_y - 6, CANVAS_X0, front_y - 1.5, width=0.3),
        _eyebrow(CANVAS_X0, front_y + 9, "Arm base", anchor="middle", colour="ink"),
        Text(
            CANVAS_X0, front_y + 14, "front edge on the line,", _NOTE, "mono", anchor="middle", colour="muted"
        ),
        Text(
            CANVAS_X0, front_y + 18, "corners in the brackets", _NOTE, "mono", anchor="middle", colour="muted"
        ),
    ]
    return [
        Group(
            tuple(items),
            id="base",
            title=(
                f"Front edge of the SO-101 base plate, {2 * BASE_HALF_WIDTH_MM:g} mm wide, "
                f"{GRID_NEAR_MM - BASE_FRONT_MM:g} mm from the grid"
            ),
            data=(("front-x-mm", f"{BASE_FRONT_MM:g}"), ("width-mm", f"{2 * BASE_HALF_WIDTH_MM:g}")),
        )
    ]


def _ruler() -> list[Item]:
    """A vertical 100 mm ruler on the left edge, beside row `C`: clear of the arm's base, on one sheet."""
    x, bottom = 10.0, 164.0
    top = bottom - RULER_MM
    ticks: list[Item] = [Line(x, top, x, bottom, width=0.35)]
    for mm in range(0, int(RULER_MM) + 1, 10):
        tall = 3.0 if mm % 50 == 0 else 1.8
        ticks.append(Line(x, bottom - mm, x + tall, bottom - mm, width=0.3))
    ticks.append(Text(x + 4.2, bottom + 0.9, "0", _LABEL, "mono", colour="muted"))
    ticks.append(Text(x + 4.2, top + 0.9, f"{RULER_MM:g} mm", _LABEL, "mono", colour="muted"))
    ticks.append(
        Text(
            x - 3.4,
            (top + bottom) / 2,
            "100 mm ruler: measure it",
            _LABEL,
            "mono",
            anchor="middle",
            rotate=-90,
        )
    )
    return [
        Group(
            tuple(ticks),
            id="ruler",
            title=f"Scale ruler, {RULER_MM:g} mm with a tick every 10 mm",
            data=(("length-mm", f"{RULER_MM:g}"),),
        )
    ]


def _notes() -> list[Item]:
    top = to_canvas(BASE_FRONT_MM, 0)[1] - 4
    indent = mono_width("2 ", _NOTE)
    steps = (
        (0.0, "1 Print at 100 %, no fit-to-page."),
        (0.0, "2 Ruler (left edge) 100 mm and"),
        (indent, "both grid sides 180 mm, or"),
        (indent, "print again."),
        (0.0, "3 Tape the mat flat; clamp the"),
        (indent, "base on its line, centred."),
    )
    key = ("zone centre: object here", "30 mm cube outline", "T1, T2: touch points", "ArUco markers 0–3")
    out: list[Item] = [_eyebrow(0, top, "Set up")]
    for i, (x, line) in enumerate(steps):
        out.append(Text(x, top + 5 + _NOTE_LEADING * i, line, _NOTE, "mono", colour="ink"))
    key_x = CANVAS_WIDTH - 64
    out.append(_eyebrow(key_x, top, "Key"))
    for i, line in enumerate(key):
        y = top + 5 + _NOTE_LEADING * i
        out.append(Text(key_x + 6, y, line, _NOTE, "mono", colour="ink"))
        ix, iy = key_x + 1.8, y - 0.9
        if i == _KEY_CROSS:
            out += [Line(ix - 1.6, iy, ix + 1.6, iy, width=0.3), Line(ix, iy - 1.6, ix, iy + 1.6, width=0.3)]
        elif i == _KEY_TICKS:
            out += [
                Line(ix - 1.4, iy - 1.4, ix + 1.4, iy - 1.4, width=0.25, colour="rule"),
                Line(ix - 1.4, iy - 1.4, ix - 1.4, iy + 1.4, width=0.25, colour="rule"),
            ]
        elif i == _KEY_RING:
            out.append(Circle(ix, iy, 1.4, stroke="accent", width=0.35))
        else:
            out.append(Rect(Box(ix - 1.3, iy - 1.3, 2.6, 2.6), fill="marker"))
    return out


def _footer() -> list[Item]:
    y = CANVAS_HEIGHT - 2
    return [
        Line(0, y - 5, CANVAS_WIDTH, y - 5, width=0.2, colour="rule"),
        Text(
            0,
            y,
            f"{MAT_ID} · zones A1–C3 · base-frame millimetres in mat.json",
            _LABEL,
            "mono",
            colour="muted",
        ),
        Text(CANVAS_WIDTH, y, "CC BY 4.0 · Benchtop Lab", _LABEL, "mono", anchor="end", colour="muted"),
    ]


def canvas_items(paper_label: str) -> tuple[Item, ...]:
    """Everything on the mat, in canvas millimetres.

    Args:
        paper_label: The paper named in the header ("Print at 100 % on …").

    Returns:
        Header, dimensions, grid and zones, touch points, fiducials, base, notes, ruler and footer.
    """
    return (
        *_header(paper_label),
        *_dimensions(),
        *_grid(),
        *_touch_points(),
        *_fiducials(),
        *_base(),
        *_notes(),
        *_ruler(),
        *_footer(),
    )
