# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Ask MuJoCo where the tool-centre point is for a few arm poses (P1, chapter 1)."""

import mujoco
import numpy as np

from benchtop_sim.so101 import so101_model_path

model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
data = mujoco.MjData(model)
tcp = model.site("gripperframe").id

poses_deg = {  # the five arm joints, in LeRobot degrees
    "zero": [0, 0, 0, 0, 0],
    "home": [0, -60, 60, 35, 0],
    "pan 90": [90, 0, 0, 0, 0],
}
for name, degrees in poses_deg.items():
    data.qpos[:5] = np.radians(degrees)  # MuJoCo works in radians
    mujoco.mj_kinematics(model, data)  # geometry only: no forces, no time step
    x, y, z = 1000 * data.site_xpos[tcp]
    print(f"{name:<7} TCP at x={x:6.1f}  y={y:6.1f}  z={z:6.1f} mm")
