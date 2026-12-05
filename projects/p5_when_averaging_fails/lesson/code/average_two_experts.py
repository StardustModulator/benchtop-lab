# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Chapter 2: the left-route expert, the right-route expert and the average of their commands, on 5 seeds."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchtop_sim import BenchtopEnv, EnvConfig, ObstaclePlaceTask
from benchtop_sim.route import route_name
from blends import AverageOfTwo, Blend, LeftOnly

env = BenchtopEnv(ObstaclePlaceTask(), EnvConfig(cameras=(), environment_state=True))
policies = {"left only": LeftOnly(), "right only": Blend(0.0), "average": AverageOfTwo()}
print(f"{'seed':>4}  {'policy':<10}  {'success':<7}  {'route':<5}  {'steps on wall':>13}")
for seed in range(5):
    for name, policy in policies.items():
        policy.bind(env)
        obs, info = env.reset(seed=seed)
        policy.reset(obs, info)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy.act(obs, info))
            done = terminated or truncated
        metrics = info["metrics"]
        route = route_name(float(metrics["route"]))
        wall = int(metrics["collisions_with_obstacle"])
        print(f"{seed:>4}  {name:<10}  {str(info['is_success']):<7}  {route:<5}  {wall:>13}")
env.close()
