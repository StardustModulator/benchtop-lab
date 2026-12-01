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

import numpy as np
import numpy.typing as npt

__all__ = ["jaw_heading", "tool_down_rotation", "yaw_of"]

FloatArray = npt.NDArray[np.float64]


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
