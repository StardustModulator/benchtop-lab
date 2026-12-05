# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Print the SO-101's kinematic chain as the MJCF file describes it (P1, chapter 1)."""

import math

import mujoco

from benchtop_sim.so101 import so101_model_path

model = mujoco.MjModel.from_xml_path(str(so101_model_path()))

print(f"{'body':<11} {'parent':<10} {'offset from parent (mm)':<26} {'joint':<13} range (deg)")
for body in range(2, 7):  # shoulder ... gripper: the bodies the five arm joints move
    parent = model.body(model.body_parentid[body]).name
    offset = " ".join(f"{1000 * v:7.1f}" for v in model.body_pos[body])
    joint = model.body_jntadr[body]
    low, high = (math.degrees(v) for v in model.jnt_range[joint])
    name = model.joint(joint).name
    print(f"{model.body(body).name:<11} {parent:<10} {offset:<26} {name:<13} {low:.0f} to {high:.0f}")

tcp = model.site("gripperframe")
offset = " ".join(f"{1000 * v:7.1f}" for v in model.site_pos[tcp.id])
print(f"{'TCP site':<11} {model.body(tcp.bodyid[0]).name:<10} {offset}")
print("every joint axis, in its own body's frame:", {tuple(axis) for axis in model.jnt_axis[:5].tolist()})
