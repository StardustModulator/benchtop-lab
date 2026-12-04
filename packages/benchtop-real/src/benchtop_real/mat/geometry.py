# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The grid mat's physical geometry, in millimetres in the arm's base frame.

The frame is the simulator's: origin at the SO-101's base frame on the table top, `x` forward (away from the
base, the direction the arm reaches at `shoulder_pan = 0`), `y` to the robot's left. Seen from above with the
base at the bottom of the page, `x` points up the page and `y` to the left.

Every printed size derives from the constants here, so the drawing, the tests and the published `mat.json`
cannot disagree:

- **Zones**: a 3 × 3 grid of 60 mm squares with centres at `x` = 160, 220, 280 mm and `y` = +60, 0, −60 mm.
  Rows run from `A` (nearest the robot) to `C`, columns from `1` (the robot's left) to `3` (ADR-046). Every
  centre lies inside the simulator's pick-task workspace (radius 155–290 mm, ±50° from straight ahead); a test
  keeps it so. Each zone has a cross at its centre and corner ticks of a 30 mm square (the cube's footprint).
- **Base**: the front edge and front corners of the SO-101's base plate (its footprint is 87 × 111 mm, `x`
  −22.4 to 64.6 mm, `y` ±55.5 mm, measured from the simulator's model).
- **Fiducials**: four ArUco markers (OpenCV's `DICT_4X4_50`, ids 0–3), 24 mm, one beyond each corner of the
  grid, so a camera image can be matched to the mat.
- **Touch points** `T1` and `T2`: two interior grid intersections, ringed, for an absolute calibration check.
- **Scale checks**: a 100 mm ruler and the grid's 180 mm sides, to confirm the print is at 100 %.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from benchtop_real.evaluation.protocol import MAT_ID, ZONES

__all__ = [
    "BASE_FRONT_MM",
    "BASE_HALF_WIDTH_MM",
    "BASE_REAR_MM",
    "CUBE_MM",
    "FIDUCIALS",
    "FIDUCIAL_DICTIONARY",
    "FIDUCIAL_GAP_MM",
    "FIDUCIAL_MM",
    "GRID_FAR_MM",
    "GRID_HALF_WIDTH_MM",
    "GRID_MM",
    "GRID_NEAR_MM",
    "MAT_ID",
    "RULER_MM",
    "TOUCH_POINTS",
    "ZONE_MM",
    "Fiducial",
    "TouchPoint",
    "ZoneSpot",
    "mat_spec",
    "zone_spots",
]

ZONE_MM: Final = 60.0
"""Side of one zone."""

GRID_MM: Final = 3 * ZONE_MM
"""Side of the whole 3 × 3 grid (180 mm)."""

GRID_NEAR_MM: Final = 130.0
"""`x` of the grid's near edge (row `A`'s edge nearest the robot)."""

GRID_FAR_MM: Final = GRID_NEAR_MM + GRID_MM
"""`x` of the grid's far edge (310 mm)."""

GRID_HALF_WIDTH_MM: Final = GRID_MM / 2
"""The grid spans `y` from −90 to +90 mm, centred on the arm."""

CUBE_MM: Final = 30.0
"""Side of the square outlined by corner ticks in each zone: the 3 cm cube's footprint."""

BASE_FRONT_MM: Final = 64.6
"""`x` of the front edge of the SO-101's base plate (the simulator's base mesh at table height)."""

BASE_REAR_MM: Final = -22.4
"""`x` of the rear edge of the base plate."""

BASE_HALF_WIDTH_MM: Final = 55.5
"""The base plate spans `y` from −55.5 to +55.5 mm."""

FIDUCIAL_MM: Final = 24.0
"""Side of each ArUco marker, black border included (6 × 6 cells of 4 mm)."""

FIDUCIAL_GAP_MM: Final = 4.0
"""White gap between a marker and the grid's corner (also the marker's quiet zone, one cell)."""

FIDUCIAL_DICTIONARY: Final = "DICT_4X4_50"
"""OpenCV ArUco dictionary of the markers."""

RULER_MM: Final = 100.0
"""Length of the printed scale ruler."""


@dataclass(frozen=True)
class ZoneSpot:
    """Where one zone lies on the mat.

    Attributes:
        id: Zone id, `A1` … `C3` (ADR-046).
        name: The zone in words, e.g. `near left`.
        x_mm: `x` of the zone's centre (its cross).
        y_mm: `y` of the zone's centre.
    """

    id: str
    name: str
    x_mm: float
    y_mm: float


@dataclass(frozen=True)
class Fiducial:
    """One ArUco marker beyond a corner of the grid.

    Attributes:
        id: Marker id in `DICT_4X4_50`.
        corner: Which grid corner it sits beyond, e.g. `far left`.
        x_mm: `x` of the marker's centre.
        y_mm: `y` of the marker's centre.
    """

    id: int
    corner: str
    x_mm: float
    y_mm: float


@dataclass(frozen=True)
class TouchPoint:
    """A ringed grid intersection for the absolute calibration check.

    Attributes:
        id: `T1` or `T2`.
        x_mm: `x` of the intersection.
        y_mm: `y` of the intersection.
        between: The four zones that meet there.
    """

    id: str
    x_mm: float
    y_mm: float
    between: tuple[str, str, str, str]


def zone_spots() -> tuple[ZoneSpot, ...]:
    """The nine zones with their centres, in the protocol's order (`A1, A2, A3, B1, …, C3`).

    Returns:
        One `ZoneSpot` per zone of `benchtop_real.evaluation.ZONES`.

    Examples:
        >>> [(s.id, s.x_mm, s.y_mm) for s in zone_spots()[:3]]
        [('A1', 160.0, 60.0), ('A2', 160.0, 0.0), ('A3', 160.0, -60.0)]
    """
    return tuple(
        ZoneSpot(
            id=zone.id,
            name=zone.name,
            x_mm=GRID_NEAR_MM + (zone.row + 0.5) * ZONE_MM,
            y_mm=GRID_HALF_WIDTH_MM - (zone.column + 0.5) * ZONE_MM,
        )
        for zone in ZONES
    )


_FIDUCIAL_OFFSET: Final = GRID_HALF_WIDTH_MM + FIDUCIAL_GAP_MM + FIDUCIAL_MM / 2

FIDUCIALS: Final[tuple[Fiducial, ...]] = (
    Fiducial(0, "far left", GRID_FAR_MM + FIDUCIAL_GAP_MM + FIDUCIAL_MM / 2, _FIDUCIAL_OFFSET),
    Fiducial(1, "far right", GRID_FAR_MM + FIDUCIAL_GAP_MM + FIDUCIAL_MM / 2, -_FIDUCIAL_OFFSET),
    Fiducial(2, "near right", GRID_NEAR_MM - FIDUCIAL_GAP_MM - FIDUCIAL_MM / 2, -_FIDUCIAL_OFFSET),
    Fiducial(3, "near left", GRID_NEAR_MM - FIDUCIAL_GAP_MM - FIDUCIAL_MM / 2, _FIDUCIAL_OFFSET),
)
"""The four markers, clockwise from the far-left corner as seen from above with the base at the bottom."""

TOUCH_POINTS: Final[tuple[TouchPoint, ...]] = (
    TouchPoint("T1", GRID_NEAR_MM + ZONE_MM, GRID_HALF_WIDTH_MM - ZONE_MM, ("A1", "A2", "B1", "B2")),
    TouchPoint("T2", GRID_NEAR_MM + 2 * ZONE_MM, -(GRID_HALF_WIDTH_MM - ZONE_MM), ("B2", "B3", "C2", "C3")),
)
"""Two interior grid intersections, near-left and far-right of centre, so the two touch poses differ."""


def mat_spec() -> dict[str, object]:
    """The mat's geometry as plain data (written beside the printable files as `mat.json`).

    Returns:
        A JSON-ready dict: mat id, frame, units, grid, zones, base, fiducials, touch points and ruler.
    """
    return {
        "mat": MAT_ID,
        "frame": "SO-101 base frame on the table top: x forward (away from the base), y to the robot's left",
        "units": "mm",
        "grid": {
            "zone": ZONE_MM,
            "size": GRID_MM,
            "x": [GRID_NEAR_MM, GRID_FAR_MM],
            "y": [-GRID_HALF_WIDTH_MM, GRID_HALF_WIDTH_MM],
            "rows": "A (near) to C (far)",
            "columns": "1 (robot's left) to 3 (robot's right)",
            "cube_outline": CUBE_MM,
        },
        "zones": [{"id": s.id, "name": s.name, "x": s.x_mm, "y": s.y_mm} for s in zone_spots()],
        "base": {
            "front_edge_x": BASE_FRONT_MM,
            "rear_edge_x": BASE_REAR_MM,
            "y": [-BASE_HALF_WIDTH_MM, BASE_HALF_WIDTH_MM],
        },
        "fiducials": {
            "dictionary": FIDUCIAL_DICTIONARY,
            "size": FIDUCIAL_MM,
            "markers": [{"id": f.id, "corner": f.corner, "x": f.x_mm, "y": f.y_mm} for f in FIDUCIALS],
        },
        "touch_points": [
            {"id": t.id, "x": t.x_mm, "y": t.y_mm, "between": list(t.between)} for t in TOUCH_POINTS
        ],
        "ruler": RULER_MM,
    }
