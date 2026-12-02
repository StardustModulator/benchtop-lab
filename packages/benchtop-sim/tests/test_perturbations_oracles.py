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
"""How far a count may sit from `MEASURED_NOISE_LADDER` on another machine.

MuJoCo's contact solver is not bit-identical across CPUs and BLAS builds, and a noisy open-loop grasp near the
edge of success can flip either way: GitHub's runners solve 10 `push` seeds at severity 3 where the reference
machine solves 12. A larger shift means an oracle, a band or MuJoCo itself changed, so re-measure.
"""


@pytest.mark.parametrize("task", ORACLES)
def test_action_noise_costs_the_oracles_more_success_at_each_severity(task: str) -> None:
    """The documented ladder: 18–20, 14–17 and 7–13 of 20 seeds at severities 1, 2 and 3.

    The counts must also stay within `LADDER_DRIFT_SEEDS` of the reference measurement: if a change moves
    them further, re-measure and update `MEASURED_NOISE_LADDER` (the ADR-028 item 3 bands must still hold).
    """
    rates = [successes(task, f"action_noise:{severity}") for severity in SEVERITIES]
    assert rates == sorted(rates, reverse=True), rates
    assert rates[0] >= 18, rates  # mild: about a servo's own jitter
    assert 14 <= rates[1] <= 17, rates
    assert 7 <= rates[2] <= 13, rates  # strong: open-loop grasps fail often
    reference = MEASURED_NOISE_LADDER[task]
    assert all(abs(got - want) <= LADDER_DRIFT_SEEDS for got, want in zip(rates, reference, strict=True)), (
        rates,
        reference,
    )


def test_the_reference_ladder_sits_inside_the_documented_bands() -> None:
    """The pinned reference itself obeys ADR-028 item 3, so the drift tolerance cannot hide a broken band."""
    for task, (mild, moderate, strong) in MEASURED_NOISE_LADDER.items():
        assert mild >= 18, task
        assert 14 <= moderate <= 17, task
        assert 7 <= strong <= 13, task
        assert mild >= moderate >= strong, task
