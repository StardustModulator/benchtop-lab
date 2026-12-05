# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Which way the TCP frame's axes point at the home pose (P1, chapter 5)."""

import mujoco
import numpy as np

from benchtop_sim.so101 import so101_model_path

model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
data = mujoco.MjData(model)
data.qpos[:5] = np.radians([0, -60, 60, 35, 0])  # home
mujoco.mj_kinematics(model, data)
axes = data.site_xmat[model.site("gripperframe").id].reshape(3, 3)  # columns: the TCP's x, y, z in the base
for name, column in zip("xyz", axes.T, strict=True):
    print(f"TCP {name} axis in the base frame: {np.round(column, 2) + 0.0}")
