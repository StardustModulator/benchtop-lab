# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Rigid poses and rotation helpers shared by the kinematics and IK modules.

Rotations are 3 x 3 matrices whose columns are a frame's axes in world coordinates; quaternions use MuJoCo's
`(w, x, y, z)` order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import mujoco
import numpy as np
import numpy.typing as npt

__all__ = ["FloatArray", "Pose", "quat_to_matrix", "readonly", "rotation_angle", "rotation_log"]

FloatArray = npt.NDArray[np.float64]

_TINY: Final[float] = 1e-12


def readonly(array: FloatArray) -> FloatArray:
    """Mark `array` read-only and return it."""
    array.setflags(write=False)
    return array


def quat_to_matrix(quat: npt.ArrayLike) -> FloatArray:
    """Return the rotation matrix of a unit quaternion `(w, x, y, z)`."""
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3)


def rotation_log(rotation: npt.ArrayLike) -> FloatArray:
    """Return the rotation vector (axis times angle, radians) of a rotation matrix.

    The result is the shortest rotation: its norm lies in `[0, pi]`.

    Args:
        rotation: A 3 x 3 rotation matrix.

    Returns:
        A vector of shape `(3,)`.

    Examples:
        >>> rotation_log([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).round(4).tolist()  # 90 degrees about +x
        [1.5708, 0.0, 0.0]
    """
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=np.float64).reshape(9))
    if quat[0] < 0.0:
        quat = -quat
    sin_half = float(np.linalg.norm(quat[1:]))
    if sin_half < _TINY:
        return np.asarray(2.0 * quat[1:], dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, float(quat[0]))
    return np.asarray(quat[1:] * (angle / sin_half), dtype=np.float64)


def rotation_angle(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Return the angle in radians of the rotation that takes orientation `a` to orientation `b`.

    Args:
        a: A 3 x 3 rotation matrix.
        b: A 3 x 3 rotation matrix.

    Returns:
        The geodesic distance between the two orientations, in `[0, pi]`.
    """
    relative = np.asarray(b, dtype=np.float64) @ np.asarray(a, dtype=np.float64).T
    return float(np.linalg.norm(rotation_log(relative)))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Pose:
    """A rigid pose in the world frame.

    Attributes:
        position: Origin of the frame, metres, shape `(3,)` (read-only).
        rotation: Rotation matrix whose columns are the frame's axes in world coordinates, shape `(3, 3)`
            (read-only).
    """

    position: FloatArray
    rotation: FloatArray

    def __init__(self, position: npt.ArrayLike, rotation: npt.ArrayLike) -> None:
        position = np.array(position, dtype=np.float64)
        rotation = np.array(rotation, dtype=np.float64)
        if position.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError(
                f"A Pose needs a position of shape (3,) and a rotation of shape (3, 3); got {position.shape} "
                f"and {rotation.shape}."
            )
        if not (np.all(np.isfinite(position)) and np.all(np.isfinite(rotation))):
            raise ValueError("A Pose must be finite; got NaN or infinity in its position or rotation.")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0.0:
            raise ValueError(
                "A Pose rotation must be orthonormal with determinant +1. Build it from a quaternion with "
                "`Pose.from_quat` if you have one."
            )
        object.__setattr__(self, "position", readonly(position))
        object.__setattr__(self, "rotation", readonly(rotation))

    @classmethod
    def from_quat(cls, position: npt.ArrayLike, quat: npt.ArrayLike) -> Pose:
        """Build a pose from a position and a unit quaternion in MuJoCo's `(w, x, y, z)` order.

        Args:
            position: Origin in metres.
            quat: Quaternion `(w, x, y, z)`; it is normalised first.

        Returns:
            The pose.

        Raises:
            ValueError: If the quaternion is not four finite numbers with a non-zero norm.
        """
        q = np.array(quat, dtype=np.float64)
        if q.shape != (4,) or not np.all(np.isfinite(q)) or float(np.linalg.norm(q)) < _TINY:
            raise ValueError(
                f"A quaternion must be four finite numbers (w, x, y, z), not all zero; got {quat!r}."
            )
        return cls(np.asarray(position, dtype=np.float64), quat_to_matrix(q / np.linalg.norm(q)))

    @property
    def quat(self) -> FloatArray:
        """The orientation as a unit quaternion `(w, x, y, z)` with `w >= 0`."""
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(self.rotation).reshape(9))
        return quat if quat[0] >= 0.0 else -quat

    def matrix(self) -> FloatArray:
        """Return the 4 x 4 homogeneous transform from this frame to the world."""
        transform = np.eye(4)
        transform[:3, :3] = self.rotation
        transform[:3, 3] = self.position
        return transform

    def distance_to(self, other: Pose) -> tuple[float, float]:
        """Return the position distance (metres) and the rotation angle (radians) between two poses."""
        return float(np.linalg.norm(other.position - self.position)), rotation_angle(
            self.rotation, other.rotation
        )
