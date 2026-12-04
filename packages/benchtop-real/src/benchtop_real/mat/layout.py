# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Place the grid mat's canvas (`canvas.py`) on paper and cut it into printable sheets.

The canvas is the same for every paper, so the zones are the same size on every print. A3 and US Tabloid hold
it on one portrait sheet; A4 and US Letter hold it on two landscape sheets that overlap by 12 mm: sheet 1 is
cut along a dashed line and laid on sheet 2 so that its half `+` marks meet the full ones, then taped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from benchtop_real.mat.canvas import CANVAS_HEIGHT, CANVAS_WIDTH, canvas_items
from benchtop_real.mat.drawing import Box, Item, Line, Sheet, Text, View
from benchtop_real.mat.geometry import MAT_ID, ZONE_MM

__all__ = ["OVERLAP_MM", "PAPERS", "SEAM_Y", "Paper", "paper", "sheets"]

SEAM_Y: Final = 172.0
"""Canvas `y` of the cut line of a two-sheet print: between row `B`'s crosses and the `A`/`B` grid line."""
OVERLAP_MM: Final = 12.0
"""Height of the band printed on both sheets of a two-sheet print, centred on the seam."""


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
