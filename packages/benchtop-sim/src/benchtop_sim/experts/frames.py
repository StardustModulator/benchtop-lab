# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tool-frame orientations for a top-down SO-101 grasp or push.

The tool frame is the `gripperframe` site: its `x` axis (`benchtop_sim.kinematics.APPROACH_AXIS`) points
out between the fingertips, and its `z` axis is the jaw axis the fingers open along. These helpers build
that frame with `x` straight down. They are pure functions of angles, shared by the experts so a grasp and
a push describe the wrist the same way.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = ["NEAR_OBSTACLE_M", "clear_heading", "jaw_heading", "tool_down_rotation", "yaw_of"]

FloatArray = npt.NDArray[np.float64]

NEAR_OBSTACLE_M: Final[float] = 0.12
"""An obstacle centre this close to the cube may catch an open jaw (ADR-023)."""

_COS_45: Final[float] = math.sqrt(0.5)


def tool_down_rotation(heading: float) -> FloatArray:
    """Rotation of the tool frame pointing straight down, jaw axis (`z`) along `heading`.

    Args:
        heading: Direction of the jaw axis in the table plane, radians from the world `+x` axis.

    Returns:
        A 3×3 rotation whose columns are the tool's `x` (approach, down), `y` and `z` (jaw) axes.

    Examples:
        >>> tool_down_rotation(0.0)[:, 0].round(3).tolist()
        [0.0, 0.0, -1.0]
        >>> tool_down_rotation(0.0)[:, 2].round(3).tolist()
        [1.0, 0.0, 0.0]
    """
    approach = np.array([0.0, 0.0, -1.0])
    jaw = np.array([math.cos(heading), math.sin(heading), 0.0])
    return np.column_stack([approach, np.cross(jaw, approach), jaw])


def yaw_of(quat: npt.ArrayLike) -> float:
    """Yaw (rotation about the world `z` axis) of a unit quaternion `(w, x, y, z)`, radians.

    Examples:
        >>> yaw_of((1.0, 0.0, 0.0, 0.0))
        0.0
    """
    quaternion = np.asarray(quat, dtype=np.float64)
    w, x, y, z = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def jaw_heading(cube_yaw: float, toward: float) -> float:
    """The cube face normal (its yaw modulo 90°) closest to `toward`.

    Pointing the jaw axis along that normal puts the fingertips on a pair of faces.

    Args:
        cube_yaw: Yaw of the cube, radians.
        toward: Preferred direction of the jaw axis in the table plane, radians.

    Returns:
        The heading to pass to `tool_down_rotation`.

    Examples:
        >>> round(jaw_heading(0.0, math.pi / 2), 5)
        1.5708
    """
    quarter = math.pi / 2.0
    return cube_yaw + round((toward - cube_yaw) / quarter) * quarter


def clear_heading(
    cube_yaw: float, cube_xy: npt.ArrayLike, obstacle_xy: npt.ArrayLike, *, near_m: float = NEAR_OBSTACLE_M
) -> float:
    """The grasp's jaw heading: the face normal nearest radial, unless a jaw would open into an obstacle.

    The open jaws reach out along the jaw axis. When the obstacle (a box wall, the cube to stack on) is
    within `near_m` of the cube and the radial jaw axis points within 45° of the cube-to-obstacle line,
    the jaws take the other pair of faces instead, so they straddle the cube beside the obstacle. Of the two
    headings across that line it returns the one closer to radial, which keeps the wrist roll small. This
    is the rule `PlaceOracle` and `StackOracle` validated (ADR-023).

    Args:
        cube_yaw: Yaw of the cube, radians.
        cube_xy: Cube centre in the table plane, metres.
        obstacle_xy: Obstacle centre in the table plane, metres.
        near_m: Obstacles further than this from the cube never change the heading, metres.

    Returns:
        The heading to pass to `tool_down_rotation`.

    Examples:
        >>> round(clear_heading(0.0, (0.2, 0.0), (0.4, 0.0)), 5)  # obstacle far away: radial
        0.0
        >>> round(abs(clear_heading(0.0, (0.2, 0.0), (0.28, 0.0))), 5)  # just beyond: across
        1.5708
    """
    cube = np.asarray(cube_xy, dtype=np.float64)
    obstacle = np.asarray(obstacle_xy, dtype=np.float64)
    radial_angle = math.atan2(float(cube[1]), float(cube[0]))
    radial = jaw_heading(cube_yaw, radial_angle)
    gap = obstacle[:2] - cube[:2]
    to_obstacle = math.atan2(float(gap[1]), float(gap[0]))
    if float(np.hypot(gap[0], gap[1])) > near_m or abs(math.cos(radial - to_obstacle)) < _COS_45:
        return radial
    across = (radial + math.pi / 2.0, radial - math.pi / 2.0)
    return min(across, key=lambda heading: abs(math.remainder(heading - radial_angle, 2.0 * math.pi)))
