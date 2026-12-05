# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics and the position Jacobian of the SO-101 arm, read from its MJCF (P1, chapters 2, 3, 5).

Angles cross every function here in degrees, in the order `shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll` (LeRobot's units). Positions are in metres in the arm's base frame, which is also
the world frame of every Benchtop Lab scene.
"""

from __future__ import annotations

import math
from typing import Final

import mujoco
import numpy as np
import numpy.typing as npt

from benchtop_sim.so101 import so101_model_path

Array = npt.NDArray[np.float64]

MODEL: Final = mujoco.MjModel.from_xml_path(str(so101_model_path()))
"""The arm on its own (no table, no cube). Every offset, quaternion and joint range comes from here."""

ARM_JOINTS: Final = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
"""The five arm joints, from the base outwards: the order of every `q_deg`."""

ARM_BODIES: Final = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
"""The body each joint turns, in the same order. Each joint turns about its body's own z axis."""

TCP_SITE: Final = "gripperframe"
"""The tool-centre point: a site on the gripper body, between the fingertips."""

LOWER_DEG: Final[Array] = np.degrees([MODEL.joint(name).range[0] for name in ARM_JOINTS])
UPPER_DEG: Final[Array] = np.degrees([MODEL.joint(name).range[1] for name in ARM_JOINTS])
"""The joint limits, degrees (chapter 1's table)."""

HOME_DEG: Final[Array] = np.array([0.0, -60.0, 60.0, 35.0, 0.0])
"""The home pose the checker starts every IK solve from."""


def transform(position: npt.ArrayLike, quat_wxyz: npt.ArrayLike) -> Array:
    """A 4 x 4 homogeneous transform from a position and a `(w, x, y, z)` quaternion (chapter 2)."""
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quat_wxyz, dtype=np.float64))
    t = np.eye(4)
    t[:3, :3] = rotation.reshape(3, 3)
    t[:3, 3] = np.asarray(position, dtype=np.float64)
    return t


def rot_z(angle_rad: float) -> Array:
    """A 4 x 4 rotation about the z axis, the axis every SO-101 joint turns about in its own frame."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = np.eye(4)
    t[:2, :2] = [[c, -s], [s, c]]
    return t


def _check_angles(q_deg: npt.ArrayLike) -> Array:
    q = np.asarray(q_deg, dtype=np.float64)
    if q.shape != (5,) or not np.all(np.isfinite(q)):
        raise ValueError(f"expected five finite arm angles in degrees, got {q_deg!r}")
    return q


# The fixed part of each link (its offset and rotation from the parent body), read once.
_LINKS: Final = [transform(MODEL.body(body).pos, MODEL.body(body).quat) for body in ARM_BODIES]
_TCP: Final = transform(MODEL.site(TCP_SITE).pos, MODEL.site(TCP_SITE).quat)


def frames(q_deg: npt.ArrayLike) -> tuple[Array, list[Array]]:
    """The TCP's 4 x 4 transform in the base frame, and each joint's frame on the way (chapter 5's helper).

    Args:
        q_deg: The five arm angles, degrees.

    Returns:
        `(tcp, joints)`: `tcp` maps TCP coordinates to the base frame; `joints[j]` is joint `j`'s body frame
        after it turns, whose z column is that joint's axis in the base frame.
    """
    q = np.radians(_check_angles(q_deg))
    t = np.eye(4)
    joints = []
    for link, angle in zip(_LINKS, q, strict=True):
        t = t @ link @ rot_z(float(angle))
        joints.append(t)
    return t @ _TCP, joints


def fk(q_deg: npt.ArrayLike) -> Array:
    """The TCP position in metres in the base frame, shape `(3,)` (chapter 2)."""
    tcp, _ = frames(q_deg)
    return tcp[:3, 3].copy()


def jacobian(q_deg: npt.ArrayLike, h: float = 1e-6) -> Array:
    """The 3 x 5 position Jacobian at `q_deg`, m/rad, by central differences of `fk` (chapter 3)."""
    q = _check_angles(q_deg)
    step = math.degrees(h)  # h is in radians; the angles are in degrees
    columns = []
    for j in range(5):
        dq = np.zeros(5)
        dq[j] = step
        columns.append((fk(q + dq) - fk(q - dq)) / (2.0 * h))
    return np.column_stack(columns)
