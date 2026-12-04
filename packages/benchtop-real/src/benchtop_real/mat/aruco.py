# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""ArUco fiducials for the grid mat's corners: OpenCV's `DICT_4X4_50`, ids 0–3, drawn as plain squares.

A marker is 6 × 6 cells: a black border one cell wide around 4 × 4 data cells (`1` = white). The bit patterns
are the dictionary's own (OpenCV, Apache-2.0); a test regenerates them with `cv2.aruco` when OpenCV is
installed and detects the drawn markers, so a wrong bit cannot ship. The mat needs no OpenCV to print.
"""

from __future__ import annotations

from typing import Final

__all__ = ["ARUCO_4X4_50", "marker_cells"]

ARUCO_4X4_50: Final[dict[int, tuple[str, str, str, str]]] = {
    0: ("1011", "0101", "0011", "0010"),
    1: ("0000", "1111", "1001", "1010"),
    2: ("0011", "0011", "0010", "1101"),
    3: ("1001", "1001", "0100", "0110"),
}
"""Data bits of markers 0–3, row by row from the top, `1` for a white cell."""


def marker_cells(marker_id: int) -> tuple[tuple[bool, ...], ...]:
    """The marker's 6 × 6 cells, row by row from the top, `True` where the cell is black.

    Args:
        marker_id: A marker id of `ARUCO_4X4_50` (0–3).

    Returns:
        Six rows of six booleans; the outer ring is all black.

    Raises:
        ValueError: If the id is not one of the mat's markers.

    Examples:
        >>> "".join("#" if black else "." for black in marker_cells(0)[1])
        '#.#..#'
    """
    if marker_id not in ARUCO_4X4_50:
        raise ValueError(f"No ArUco marker {marker_id!r} on the mat; it uses ids {sorted(ARUCO_4X4_50)}.")
    bits = ARUCO_4X4_50[marker_id]
    rows: list[tuple[bool, ...]] = [(True,) * 6]
    rows.extend((True, *(bit == "0" for bit in row), True) for row in bits)
    rows.append((True,) * 6)
    return tuple(rows)
