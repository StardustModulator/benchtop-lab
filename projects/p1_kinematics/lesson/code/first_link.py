# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the first link's transform by hand and check it against MuJoCo (P1, chapter 2)."""

import math

import mujoco
import numpy as np

from benchtop_sim.so101 import so101_model_path


def transform(position: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """A 4x4 homogeneous transform from a position and a (w, x, y, z) quaternion."""
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat_wxyz)
    t = np.eye(4)
    t[:3, :3] = rotation.reshape(3, 3)
    t[:3, 3] = position
    return t


def rot_z(angle_rad: float) -> np.ndarray:
    """A 4x4 rotation about the z axis, the axis every SO-101 joint turns about in its own frame."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = np.eye(4)
    t[:2, :2] = [[c, -s], [s, c]]
    return t


def mm(vector: np.ndarray) -> str:
    """A position in metres, printed in millimetres."""
    return "  ".join(f"{1000 * v + 0.0:6.1f}" for v in vector)


model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
data = mujoco.MjData(model)
pan_deg, lift_deg = 30.0, -45.0

# world <- shoulder <- upper_arm: each link is a fixed offset from the MJCF, then its joint's rotation.
mine = np.eye(4)
for body, angle_deg in (("shoulder", pan_deg), ("upper_arm", lift_deg)):
    b = model.body(body).id
    mine = mine @ transform(model.body_pos[b], model.body_quat[b]) @ rot_z(math.radians(angle_deg))

data.qpos[:2] = np.radians([pan_deg, lift_deg])
mujoco.mj_kinematics(model, data)
upper_arm = model.body("upper_arm").id
print("upper_arm origin, mine   (mm):", mm(mine[:3, 3]))
print("upper_arm origin, MuJoCo (mm):", mm(data.xpos[upper_arm]))
difference = np.abs(mine[:3, :3] - data.xmat[upper_arm].reshape(3, 3)).max()
tolerance = 1e-12  # float rounding, not a bug
print("rotation matrices agree to 1e-12:", bool(difference < tolerance))
