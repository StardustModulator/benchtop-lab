# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The gripper reading tells a closed grasp on air from a grasp on the cube (P1, chapter 5)."""

from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask
from benchtop_sim.experts import make_expert

env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=(), environment_state=True))

# 1. Close the gripper on nothing: hold the arm still and command 0 (closed) for one second.
obs, info = env.reset(seed=0)
command = obs["agent_pos"].copy()
command[5] = 0.0
for _ in range(30):
    obs, _, _, _, info = env.step(command)
print(f"closed on air:  gripper reads {round(float(obs['agent_pos'][5]), 1) + 0.0:5.1f} (commanded 0)")

# 2. Let the built-in expert grasp the cube, and read the gripper once the task reports `lift`
#    (the cube held at least 5 cm up). An episode lasts at most 300 steps.
obs, info = env.reset(seed=0)
expert = make_expert(env)
expert.reset(obs, info)
action = obs["agent_pos"]
for _ in range(300):
    if info["stage"] == "lift":  # the task's stage: reach, grasp, lift, hold
        break
    action = expert.act(obs, info)
    obs, _, _, _, info = env.step(action)
print(f"closed on cube: gripper reads {obs['agent_pos'][5]:5.1f} (commanded {action[5]:.0f})")
lifted_mm = 1000 * (obs["environment_state"][2] - 0.015)  # the cube's centre sits 15 mm up at rest
print(f"the task reports stage 'lift' once the cube is {lifted_mm:.0f} mm up")
env.close()
