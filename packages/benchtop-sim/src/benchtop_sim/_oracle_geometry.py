# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Geometry and trajectory helpers shared by the oracle policies (`oracles`, `carry_oracles`).

Internal: the names are public inside this module so that both oracle modules can import them without
reaching into each other's private names, but the module itself is not part of the `benchtop_sim` API.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.sweep import min_jerk

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    FloatArray = npt.NDArray[np.float64]

__all__ = ["CLOSED", "OPEN", "UP", "clear_heading", "jaw_heading", "segments"]

UP: Final = np.array([0.0, 0.0, 1.0])
"""The world's up direction."""

OPEN: Final[float] = 50.0
"""Gripper opening on approach (LeRobot 0-100): wide enough for a 3 cm cube."""

CLOSED: Final[float] = 0.0
"""Gripper fully closed (LeRobot 0-100)."""

_NEAR_BOX_M: Final[float] = 0.12  # a box centre this close to the cube may catch an open jaw
_COS_45: Final[float] = math.sqrt(0.5)


def jaw_heading(cube_yaw: float, radial: float) -> float:
    """The face normal of the cube (its yaw modulo 90 degrees) closest to the radial direction."""
    quarter = math.pi / 2.0
    return cube_yaw + round((radial - cube_yaw) / quarter) * quarter


def clear_heading(cube_yaw: float, cube: FloatArray, box: FloatArray) -> float:
    """The grasp's jaw heading: the face normal nearest radial, unless that opens a jaw into a nearby box.

    With the box within 12 cm and the radial jaw axis within 45 degrees of the cube-to-box line, it takes
    the face normal across that line instead, so the open jaws straddle the cube beside the box.
    """
    radial = jaw_heading(cube_yaw, math.atan2(cube[1], cube[0]))
    to_box = math.atan2(box[1] - cube[1], box[0] - cube[0])
    if (
        math.hypot(box[0] - cube[0], box[1] - cube[1]) > _NEAR_BOX_M
        or abs(math.cos(radial - to_box)) < _COS_45
    ):
        return radial
    across = (radial + math.pi / 2.0, radial - math.pi / 2.0)
    return min(across, key=lambda h: abs(math.remainder(h - math.atan2(cube[1], cube[0]), 2.0 * math.pi)))


def segments(start: FloatArray, waypoints: Sequence[tuple[FloatArray, int]]) -> FloatArray:
    """Joint targets through `waypoints`, each reached by a minimum-jerk segment of the given step count.

    Args:
        start: The joint vector to start from.
        waypoints: `(target, steps)` pairs, visited in order.

    Returns:
        The concatenated rows of every segment, one per control step.
    """
    rows = []
    previous = start
    for target, steps in waypoints:
        rows.append(min_jerk(previous, target, steps))
        previous = target
    return np.concatenate(rows, axis=0)
