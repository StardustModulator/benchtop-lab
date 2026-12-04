# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Lay the grid mat out on a 250 × 358 mm canvas and cut it into printable sheets.

The canvas is the same for every paper, so the zones are the same size on every print. A3 and US Tabloid hold
it on one portrait sheet; A4 and US Letter hold it on two landscape sheets that overlap by 12 mm: sheet 1 is
cut along a dashed line and laid on sheet 2 so that its half `+` marks meet the full ones, then taped.

Canvas coordinates are millimetres with `y` down; a point `(x, y)` of the base frame (`geometry.py`) lands at
`(CANVAS_X0 - y, CANVAS_Y0 - x)`, so the robot's base is at the bottom and its left on the left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_real.mat.aruco import marker_cells
from benchtop_real.mat.drawing import Box, Circle, Group, Item, Line, Rect, Sheet, Text, View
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

__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "CANVAS_X0",
    "CANVAS_Y0",
    "OVERLAP_MM",
    "PAPERS",
    "SEAM_Y",
    "Paper",
    "canvas_items",
    "paper",
    "sheets",
    "to_canvas",
]

CANVAS_WIDTH: Final = 250.0
CANVAS_HEIGHT: Final = 358.0
CANVAS_X0: Final = CANVAS_WIDTH / 2
"""Canvas `x` of the arm's centreline (`y = 0`)."""
CANVAS_Y0: Final = 372.0
"""Canvas `y` of the base frame's origin (`x = 0`), below the canvas: only the base's front is drawn."""

SEAM_Y: Final = 172.0
"""Canvas `y` of the cut line of a two-sheet print: between row `B`'s crosses and the `A`/`B` grid line."""
OVERLAP_MM: Final = 12.0
"""Height of the band printed on both sheets of a two-sheet print, centred on the seam."""

_BASE_DRAWN_TO_MM: Final = 40.0  # base-frame x where the dashed outline of the base stops
_ZONE_LINE: Final = 0.35
_KEY_CROSS, _KEY_TICKS, _KEY_RING = 0, 1, 2  # rows of the key, each with its own icon
_BORDER_LINE: Final = 0.7


@dataclass(frozen=True)
class Paper:
    """A paper size and how the mat is printed on it.

    Attributes:
        key: CLI name (`a3`, `tabloid`, `a4`, `letter`).
        label: Human name, e.g. `A4 (2 sheets)`.
        width: Sheet width as printed (landscape sheets are wider than tall), mm.
        height: Sheet height as printed, mm.
        tiles: 1 for one sheet, 2 for a two-sheet print.
        margin: Minimum unprinted border, mm.
    """

    key: str
    label: str
    width: float
    height: float
    tiles: int
    margin: float = 8.0


PAPERS: Final[tuple[Paper, ...]] = (
    Paper("a3", "A3", 297.0, 420.0, 1),
    Paper("tabloid", "US Tabloid (11 × 17 in)", 279.4, 431.8, 1),
    Paper("a4", "A4 (2 sheets)", 297.0, 210.0, 2),
    Paper("letter", "US Letter (2 sheets)", 279.4, 215.9, 2),
)
"""Every supported paper; A3 is the reference print."""


def paper(key: str) -> Paper:
    """The paper with this CLI name.

    Raises:
        ValueError: For an unknown name; the message lists the known ones.
    """
    for item in PAPERS:
        if item.key == key.strip().lower():
            return item
    raise ValueError(f"Unknown paper {key!r}; choose one of {', '.join(p.key for p in PAPERS)}.")


def to_canvas(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Canvas position of a point of the base frame (`x` forward, `y` left)."""
    return CANVAS_X0 - y_mm, CANVAS_Y0 - x_mm


def _eyebrow(x: float, y: float, text: str, *, anchor: Anchor = "start", colour: Colour = "muted") -> Text:
    return Text(x, y, text.upper(), 2.3, font="mono", anchor=anchor, colour=colour, tracking=0.08)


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
        Text(left + 3.2, top + 11.6, name.upper(), 2.1, font="mono", colour="muted", tracking=0.08),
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
        cells.append(Text(cx, label_y, f"ArUco {fid.id}", 2.1, "mono", anchor="middle", colour="muted"))
        out.append(
            Group(
                tuple(cells),
                id=f"fiducial-{fid.id}",
                title=f"ArUco marker {fid.id} ({FIDUCIAL_DICTIONARY}), {FIDUCIAL_MM:g} mm, beyond the "
                f"{fid.corner} "
                "corner of the grid",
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
            CANVAS_X0, front_y + 14, "front edge on the line,", 2.4, "mono", anchor="middle", colour="muted"
        ),
        Text(
            CANVAS_X0, front_y + 17.5, "corners in the brackets", 2.4, "mono", anchor="middle", colour="muted"
        ),
    ]
    return [
        Group(
            tuple(items),
            id="base",
            title=f"Front edge of the SO-101 base plate, {2 * BASE_HALF_WIDTH_MM:g} mm wide, "
            f"{GRID_NEAR_MM - BASE_FRONT_MM:g} "
            "mm from the grid",
            data=(("front-x-mm", f"{BASE_FRONT_MM:g}"), ("width-mm", f"{2 * BASE_HALF_WIDTH_MM:g}")),
        )
    ]


def _ruler() -> list[Item]:
    y = 336.0
    left = CANVAS_X0 - RULER_MM / 2
    ticks: list[Item] = [Line(left, y, left + RULER_MM, y, width=0.35)]
    for mm in range(0, int(RULER_MM) + 1, 10):
        tall = 3.0 if mm % 50 == 0 else 1.8
        ticks.append(Line(left + mm, y, left + mm, y - tall, width=0.3))
    ticks.append(Text(left, y + 4.2, "0", 2.3, "mono", anchor="middle", colour="muted"))
    ticks.append(
        Text(left + RULER_MM, y + 4.2, f"{RULER_MM:g} mm", 2.3, "mono", anchor="middle", colour="muted")
    )
    ticks.append(
        Text(
            CANVAS_X0,
            y + 9.0,
            "Measure: not 100 mm? Reprint at 100 % (actual size).",
            2.4,
            "mono",
            anchor="middle",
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
    steps = (
        "1  Print at 100 %, no fit-to-page.",
        "2  Check the ruler and the 180 mm",
        "   sides with a ruler.",
        "3  Tape the mat flat; clamp the base",
        "   on its line, centred.",
    )
    key = (
        "zone centre: place objects here",
        "30 mm cube outline",
        "T1, T2: calibration touch points",
        "ArUco 4×4 markers 0–3 for cameras",
    )
    out: list[Item] = [_eyebrow(0, top, "Set up")]
    out.extend(Text(0, top + 5 + 3.6 * i, line, 2.3, "mono", colour="ink") for i, line in enumerate(steps))
    key_x = CANVAS_WIDTH - 58
    out.append(_eyebrow(key_x, top, "Key"))
    for i, line in enumerate(key):
        y = top + 5 + 3.6 * i
        out.append(Text(key_x + 6, y, line, 2.3, "mono", colour="ink"))
        ix, iy = key_x + 1.8, y - 0.8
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
            f"{MAT_ID} · zones A1–C3 as in ADR-046 · base-frame millimetres in mat.json",
            2.1,
            "mono",
            colour="muted",
        ),
        Text(CANVAS_WIDTH, y, "CC BY 4.0 · Benchtop Lab", 2.1, "mono", anchor="end", colour="muted"),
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


def _registration(y: float) -> list[Item]:
    marks: list[Item] = []
    for x in (4.0, CANVAS_WIDTH - 4.0):
        marks.append(Line(x - 4, y, x + 4, y, width=0.3))
        marks.append(Line(x, y - 4, x, y + 4, width=0.3))
    return marks


def sheets(target: Paper) -> tuple[Sheet, ...]:
    """The pages that print the mat on `target`.

    Args:
        target: The paper.

    Returns:
        One sheet (A3, Tabloid) or two overlapping sheets (A4, Letter), canvas centred on each page.

    Raises:
        ValueError: If the canvas does not fit the paper within its margins (a layout bug; tests check every
            paper).
    """
    title = f"Benchtop Lab grid mat {MAT_ID} ({target.label})"
    description = (
        f"Printable grid mat {MAT_ID}: a 3 × 3 grid of {ZONE_MM:g} mm zones A1 to C3 (row A nearest the "
        "robot, "
        "column 1 on its left), a cross at each zone centre, the front edge of the arm's base at the bottom, "
        "ArUco markers 0 to 3 beyond the grid corners, calibration touch points T1 and T2 and a 100 mm ruler."
    )
    items = canvas_items(target.label)
    meta = (("mat", MAT_ID), ("paper", target.key))
    dx = (target.width - CANVAS_WIDTH) / 2
    if target.tiles == 1:
        dy = (target.height - CANVAS_HEIGHT) / 2
        _check_fits(target, dx, dy, CANVAS_HEIGHT)
        view = View(items, dx, dy, Box(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT))
        return (Sheet(target.width, target.height, (view,), title, description, meta=meta),)
    half = OVERLAP_MM / 2
    parts = ((0.0, SEAM_Y + half), (SEAM_Y - half, CANVAS_HEIGHT))
    out: list[Sheet] = []
    for number, (start, end) in enumerate(parts, start=1):
        height = end - start
        dy = (target.height - height) / 2 - start
        _check_fits(target, dx, (target.height - height) / 2, height)
        extra: list[Item] = _registration(SEAM_Y)
        if number == 1:
            extra.append(Line(0, SEAM_Y, CANVAS_WIDTH, SEAM_Y, width=0.3, colour="ink", dash=(2.0, 1.5)))
            note = (
                "Sheet 1 of 2 · cut along the dashed line · lay on sheet 2, half + marks on the full ones · "
                "tape"
            )
        else:
            note = "Sheet 2 of 2 · sheet 1 goes on top, its cut edge across the + marks · tape the seam"
        view = View((*items, *extra), dx, dy, Box(0, start, CANVAS_WIDTH, height))
        side = Text(
            dx / 2 + 1,
            target.height / 2,
            note.upper(),
            2.1,
            "mono",
            anchor="middle",
            colour="muted",
            rotate=-90,
            tracking=0.08,
        )
        out.append(
            Sheet(
                target.width,
                target.height,
                (view, side),
                title,
                f"{description} Sheet {number} of 2.",
                number=number,
                count=2,
                meta=meta,
            )
        )
    return tuple(out)


def _check_fits(target: Paper, left: float, top: float, height: float) -> None:
    if (
        left < target.margin
        or top < target.margin - 1e-9
        or height > target.height - 2 * target.margin + 1e-9
    ):
        raise ValueError(
            f"The mat does not fit {target.label} with {target.margin:g} mm margins "
            f"(needs {CANVAS_WIDTH:g} × {height:g} mm on {target.width:g} × {target.height:g} mm)."
        )
