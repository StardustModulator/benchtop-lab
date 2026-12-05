# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a pick_lift expert observes at the start of an episode, and what one step reports (P1, chapter 5)."""

import numpy as np

from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask

env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=(), environment_state=True))
obs, info = env.reset(seed=0)
np.set_printoptions(precision=3, suppress=True)
print("agent_pos (5 joints in degrees, gripper 0-100):", obs["agent_pos"])
print("environment_state (cube xyz in m, quaternion w x y z):", obs["environment_state"])

hold_still = obs["agent_pos"].copy()  # command the joints to stay where they are
obs, reward, terminated, truncated, info = env.step(hold_still)
print(f"after one step: stage={info['stage']!r}  is_success={info['is_success']}  terminated={terminated}")
print("info keys:", sorted(info))
env.close()
