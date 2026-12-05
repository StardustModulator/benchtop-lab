# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The SO-101's position Jacobian at two poses: by finite differences and from MuJoCo (P1, chapter 3)."""

import math

import mujoco
import numpy as np

from benchtop_sim.so101 import ARM_JOINTS, so101_model_path

model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
data = mujoco.MjData(model)
tcp = model.site("gripperframe").id


def tcp_of(q: np.ndarray) -> np.ndarray:
    """MuJoCo's tool-centre point for five arm joint angles in radians."""
    data.qpos[:5] = q
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[tcp].copy()


def finite_difference_jacobian(q: np.ndarray, step: float = 1e-6) -> np.ndarray:
    """3x5: column j is how the TCP moves per radian of joint j (central differences)."""
    columns = []
    for j in range(5):
        dq = np.zeros(5)
        dq[j] = step
        columns.append((tcp_of(q + dq) - tcp_of(q - dq)) / (2 * step))
    return np.stack(columns, axis=1)


for name, degrees in {"home": [0, -60, 60, 35, 0], "stretched": [0, 0, -72, 0, 0]}.items():
    q = np.radians(degrees)
    jac_fd = finite_difference_jacobian(q)
    tcp_of(q)
    mujoco.mj_comPos(model, data)  # mj_jacSite reads cdof and subtree_com, which mj_comPos computes
    jac_mj = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jac_mj, None, tcp)
    jac_mj = jac_mj[:, :5]
    same = np.allclose(jac_fd, jac_mj, atol=1e-6)
    print(f"{name} {degrees}: finite differences match MuJoCo to 1e-6: {same}")
    mm_per_degree = 1000 * np.linalg.norm(jac_mj, axis=0) * math.pi / 180
    moves = (f"{j} {v:.1f}" for j, v in zip(ARM_JOINTS, mm_per_degree, strict=True))
    print("  mm the TCP moves per degree:", "  ".join(moves))
    directions, singular, _ = np.linalg.svd(jac_mj)
    condition = singular[0] / singular[-1]
    print(f"  singular values (m/rad): {np.round(singular, 3)}  condition number {condition:.0f}")
    weakest = directions[:, -1] * np.sign(directions[2, -1])  # the direction the TCP can barely move in
    print("  weakest TCP direction (x, y, z):", np.round(weakest, 2) + 0.0)
