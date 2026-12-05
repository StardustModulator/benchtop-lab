# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure how far three classic forward-kinematics bugs land from the right answer (P1, chapter 2).

MuJoCo plays the role of a correct fk(); each bug is imitated with MuJoCo too, so the numbers are what a
learner's code with that bug would score on the grader's 1,000 random configurations.
"""

import mujoco
import numpy as np

from benchtop_sim.so101 import so101_model_path

model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
data = mujoco.MjData(model)
tcp = model.site("gripperframe").id
gripper_body = model.site_bodyid[tcp]
low, high = model.jnt_range[:5].T
rng = np.random.default_rng(0)
configurations = rng.uniform(low, high, size=(1000, 5))  # radians, inside the joint limits


def tcp_of(q: np.ndarray) -> np.ndarray:
    """MuJoCo's tool-centre point for five arm joint angles in radians."""
    data.qpos[:5] = q
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[tcp].copy()


def errors_mm(bug: str) -> np.ndarray:
    """Distance from the right TCP for every configuration, with one bug."""
    out = []
    for q in configurations:
        right = tcp_of(q)
        if bug == "stops at the gripper body origin":  # forgets the TCP site's fixed offset
            wrong = data.xpos[gripper_body].copy()
        elif bug == "degrees used as radians":  # passes LeRobot degrees straight to cos and sin
            wrong = tcp_of(np.degrees(q))
        else:  # "shoulder_lift and elbow_flex swapped": a joint-order slip
            wrong = tcp_of(q[[0, 2, 1, 3, 4]])
        out.append(1000 * np.linalg.norm(wrong - right))
    return np.array(out)


print(f"{'bug':<36} {'median':>8} {'max':>8}   (mm; the Pass bar is max < 1 mm)")
BUGS = ("stops at the gripper body origin", "degrees used as radians", "shoulder_lift and elbow_flex swapped")
for bug in BUGS:
    e = errors_mm(bug)
    print(f"{bug:<36} {np.median(e):8.1f} {e.max():8.1f}")
