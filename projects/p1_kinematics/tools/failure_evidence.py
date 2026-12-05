# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The measurements behind the reference solution's failure analysis (solution/reflections.md).

Run from the project folder (it takes a few seconds); the output is recorded in reference/failure-evidence.txt
and a test keeps the two in step:

    PYTHONPATH=solution uv run python tools/failure_evidence.py

1. Millimetres per degree at a grasp pose, from the solution's own jacobian() and fk().
2. Two noise-suite failures replayed outside the grader (same seed, action noise severity 2), printing each
   state the expert enters with the gripper reading and the TCP's distance from the grasp point.
"""

import math

import numpy as np
from p1.expert import PickLiftFSM, top_down_rotation
from p1.ik import ik
from p1.kinematics import ARM_JOINTS, fk, jacobian

from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask
from benchtop_sim.perturbations import ActionNoise

GRASP_M = np.array([0.22, 0.0, 0.008])  # a grasp point 22 cm in front of the base, 8 mm above the table
SEEDS = (6171956578112714468, 5812285623445564188)  # a missed grasp and a slow recovery in the noise suite


def millimetres_per_degree() -> None:
    q = ik(GRASP_M, np.zeros(5), top_down_rotation(0.0))
    jac = jacobian(q) * math.radians(1.0) * 1000.0  # mm at the TCP per degree of each joint
    print(f"grasp pose (degrees): {np.round(q, 1).tolist()}")
    for name, column in zip(ARM_JOINTS, jac.T, strict=True):
        print(f"  {name:<14} {float(np.linalg.norm(column)):4.1f} mm per degree")
    print(f"  independent 1-degree errors on all five (root-sum-square): {float(np.linalg.norm(jac)):.1f} mm")
    print(f"  all five +1 degree together: {float(np.linalg.norm(fk(q + 1.0) - fk(q))) * 1000:.1f} mm")


def replay(seed: int) -> None:
    env = BenchtopEnv(
        PickLiftTask(), EnvConfig(cameras=(), environment_state=True), perturbation=ActionNoise(severity=2)
    )
    expert = PickLiftFSM()
    obs, info = env.reset(seed=seed)
    expert.reset(obs, info)
    previous = None
    print(f"seed {seed}")
    for step in range(PickLiftTask().episode_length):
        action = expert.act(obs, info)
        if expert.state != previous:
            gap = float(np.linalg.norm(fk(obs["agent_pos"][:5]) - expert.grasp_m)) * 1000
            print(
                f"  step {step:3d}  {expert.state:<8} attempt {expert.attempts}  "
                f"gripper {round(float(obs['agent_pos'][5]), 1) + 0.0:5.1f}  TCP to grasp point {gap:5.1f} mm"
            )
            previous = expert.state
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    print(f"  ended at step {step + 1}: stage {info['stage']!r}, success {info['is_success']}")
    env.close()


if __name__ == "__main__":
    millimetres_per_degree()
    for seed in SEEDS:
        replay(seed)
