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


def fk(q_deg: npt.ArrayLike) -> Array:
    """The TCP position in metres in the base frame, shape `(3,)` (chapter 2).

    Args:
        q_deg: The five arm angles, degrees, in `ARM_JOINTS` order.

    Returns:
        The tool-centre point, metres, in the base frame.
    """
    q = np.radians(_check_angles(q_deg))
    # TODO 1 (chapter 2): start from np.eye(4) and walk the five ARM_BODIES from the base outwards. For each
    # body, multiply by its fixed transform, transform(MODEL.body(name).pos, MODEL.body(name).quat), then by
    # rot_z(its angle), as lesson/code/first_link.py does for the first two. Finish with the TCP site's own
    # transform (MODEL.site(TCP_SITE).pos and .quat) and return the position column of the result.
    # Do not call mj_kinematics or any other MuJoCo function that computes frames for you.
    del q
    raise NotImplementedError("TODO 1: complete fk() in p1/kinematics.py (lesson chapter 2)")


def jacobian(q_deg: npt.ArrayLike, h: float = 1e-6) -> Array:
    """The 3 x 5 position Jacobian at `q_deg`, m/rad, by central differences of `fk` (chapter 3).

    Args:
        q_deg: The five arm angles, degrees.
        h: The finite-difference step, radians.

    Returns:
        Column `j` is how the TCP moves, in metres per radian, when joint `j` turns.
    """
    q = _check_angles(q_deg)
    # TODO 2 (chapter 3): for each joint j, nudge it by +h and by -h (convert h to degrees first: the angles
    # are in degrees, the derivative is per radian) and set column j to (fk(plus) - fk(minus)) / (2 h).
    del q
    raise NotImplementedError("TODO 2: complete jacobian() in p1/kinematics.py (lesson chapter 3)")


def frames(q_deg: npt.ArrayLike) -> tuple[Array, list[Array]]:
    """The TCP's 4 x 4 transform in the base frame, and each joint's frame on the way (chapter 5's helper).

    Args:
        q_deg: The five arm angles, degrees.

    Returns:
        `(tcp, joints)`: `tcp` maps TCP coordinates to the base frame; `joints[j]` is joint `j`'s body frame
        after it turns, whose z column is that joint's axis in the base frame.
    """
    q = np.radians(_check_angles(q_deg))
    # TODO 4 (chapter 5): move fk()'s loop here, keep each body's transform in a list as you go, and return
    # the whole TCP transform with that list. Then make fk() return frames(q_deg)[0][:3, 3].
    del q
    raise NotImplementedError("TODO 4: complete frames() in p1/kinematics.py (lesson chapter 5)")
