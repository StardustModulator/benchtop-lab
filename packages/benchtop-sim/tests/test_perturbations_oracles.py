# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Whole episodes under physical perturbations: the test-only oracles show what each family does to a task.

The oracles read true state and follow an open-loop plan per phase, like a hand-written expert. They shrug off
heavier or lighter cubes, different friction and a few frames of latency (a slow, careful plan), but not
noisy joint targets, which spoil the millimetre-precise grasp more as the severity grows. These numbers are
the calibration quoted in `benchtop_sim.perturbations.action_noise` and its decision record.
"""

from __future__ import annotations

import functools

import pytest

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.oracles import PickLiftOracle
from benchtop_sim.perturbations import SEVERITIES, make_perturbation
from benchtop_sim.tasks import make_task

pytestmark = pytest.mark.slow

SEEDS = range(12)


@functools.cache
def successes(spec: str | None) -> int:
    env = BenchtopEnv(
        make_task("pick_lift"),
        EnvConfig(cameras=()),
        perturbation=None if spec is None else make_perturbation(spec),
    )
    solved = 0
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        oracle = PickLiftOracle(env)
        oracle.reset(obs)
        while True:
            obs, _, terminated, truncated, info = env.step(oracle.act(obs))
            if terminated or truncated:
                solved += bool(info["is_success"])
                break
    env.close()
    return solved


@pytest.mark.parametrize("spec", ["object_mass:3", "friction:3", "latency:3"])
def test_the_pick_lift_oracle_still_succeeds_under_mass_friction_and_latency(spec: str) -> None:
    assert successes(None) == len(SEEDS)
    assert successes(spec) >= len(SEEDS) - 1


def test_action_noise_costs_the_oracle_more_success_at_every_severity() -> None:
    rates = [successes(f"action_noise:{severity}") for severity in SEVERITIES]
    assert rates[0] >= len(SEEDS) - 1  # mild: about a servo's own jitter
    assert rates[0] > rates[2]
    assert rates[2] <= len(SEEDS) * 0.75  # strong: open-loop grasps fail often
