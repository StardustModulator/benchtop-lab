# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Whole episodes under physical perturbations: the test-only oracles show what each family does to a task.

The oracles read true state and follow an open-loop plan per phase, like a hand-written expert. They shrug off
heavier or lighter cubes, different friction and a few frames of latency (a slow, careful plan), but not
noisy joint targets, which spoil the millimetre-precise grasp more as the severity grows. These runs are the
calibration quoted in `benchtop_sim.perturbations.action_noise` and in its decision record (20 seeds each).
"""

from __future__ import annotations

import functools
import itertools

import pytest

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.oracles import PickLiftOracle, PlaceOracle, PushOracle
from benchtop_sim.perturbations import SEVERITIES, make_perturbation
from benchtop_sim.tasks import make_task

pytestmark = pytest.mark.slow

SEEDS = range(20)
ORACLES = {"pick_lift": PickLiftOracle, "push": PushOracle, "pick_place": PlaceOracle, "sort": PlaceOracle}


@functools.cache
def successes(task: str, spec: str | None) -> int:
    """How many of `SEEDS` the task's oracle solves under `spec` (or nominally)."""
    env = BenchtopEnv(
        make_task(task),
        EnvConfig(cameras=()),
        perturbation=None if spec is None else make_perturbation(spec),
    )
    solved = 0
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        oracle = ORACLES[task](env)
        oracle.reset(obs)
        while True:
            obs, _, terminated, truncated, info = env.step(oracle.act(obs))
            if terminated or truncated:
                solved += bool(info["is_success"])
                break
    env.close()
    return solved


@pytest.mark.parametrize(
    ("task", "spec"), list(itertools.product(ORACLES, ["object_mass:3", "friction:3", "latency:3"]))
)
def test_the_oracles_still_succeed_under_mass_friction_and_latency(task: str, spec: str) -> None:
    assert successes(task, None) == len(SEEDS)
    assert successes(task, spec) >= len(SEEDS) - 1


MEASURED_NOISE_LADDER: dict[str, tuple[int, int, int]] = {
    "pick_lift": (20, 15, 8),
    "push": (18, 16, 12),
    "pick_place": (18, 14, 7),
    "sort": (19, 16, 8),
}
"""Seeds solved (of 20) under `action_noise` severities 1, 2 and 3, as measured for ADR-028 item 3."""

LADDER_DRIFT_SEEDS = 2
"""How far a count may drift from `MEASURED_NOISE_LADDER` across platforms.

Noisy open-loop grasps sit on a knife edge, so floating-point differences between CPUs and BLAS builds flip a
few borderline seeds: GitHub runners solve 10 push seeds at severity 3 where the measuring machine solved 12.
The documented bands and the monotonic order are the contract; the measured counts only catch large drift.
"""


@pytest.mark.parametrize("task", ORACLES)
def test_action_noise_costs_the_oracles_more_success_at_each_severity(task: str) -> None:
    """The documented ladder: 18–20, 14–17 and 7–13 of 20 seeds at severities 1, 2 and 3.

    Each count must also stay within `LADDER_DRIFT_SEEDS` of the measured one: if MuJoCo, an oracle or a band
    moves it further, re-measure and update `MEASURED_NOISE_LADDER` and ADR-028 item 3 together.
    """
    rates = [successes(task, f"action_noise:{severity}") for severity in SEVERITIES]
    assert rates == sorted(rates, reverse=True), rates
    assert rates[0] >= 18, rates  # mild: about a servo's own jitter
    assert 14 <= rates[1] <= 17, rates
    assert 7 <= rates[2] <= 13, rates  # strong: open-loop grasps fail often
    measured = MEASURED_NOISE_LADDER[task]
    drift = [abs(rate - pinned) for rate, pinned in zip(rates, measured, strict=True)]
    assert max(drift) <= LADDER_DRIFT_SEEDS, (rates, measured)
