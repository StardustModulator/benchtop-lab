# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted experts solve every task with an expert from the observation alone.

The short tests run a few fixed seeds in the default CI suite. The 200-seed rates are `@pytest.mark.slow`:
the pull-request slow job and nightly both run that marker, and there is no nightly-only marker. Acceptance
for S18 (`reach`, `push`, `pick_lift`), S19 (`pick_place`, `sort`, `stack`) and S20 (`obstacle_place`) is
at least 190 of 200 seeds in each region; the slow test reports every seed that misses, with the stage it
reached.
`obstacle_place`'s 200-seed rate, with its route balance, is in `test_expert_obstacle.py`.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim import (
    JOINT_LIMITS,
    BenchtopEnv,
    EnvConfig,
    ObstaclePlaceTask,
    PickLiftTask,
    PickPlaceTask,
    PushTask,
    ReachTask,
    SortTask,
    StackTask,
)
from benchtop_sim.experts import FSMExpert, make_expert
from benchtop_sim.kinematics import arm_radians, so101_chain

if TYPE_CHECKING:
    from benchtop_sim.regions import Region
    from benchtop_sim.task import Task

TASKS: dict[str, type[Task]] = {
    "reach": ReachTask,
    "push": PushTask,
    "pick_lift": PickLiftTask,
    "pick_place": PickPlaceTask,
    "sort": SortTask,
    "stack": StackTask,
    "obstacle_place": ObstaclePlaceTask,
}
CARRY = ("approach", "descend", "close", "lift", "carry", "lower", "release", "retreat", "hold")
LOW = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
HIGH = np.array([limit.lerobot_max for limit in JOINT_LIMITS])
# Phases the machine may visit, in order. A success can end the episode before the last phase.
ORDER: dict[str, tuple[str, ...]] = {
    "reach": ("move", "hold"),
    "push": ("approach", "push", "retreat", "settle"),
    "pick_lift": ("approach", "descend", "close", "lift", "hold"),
    "pick_place": CARRY,
    "sort": CARRY,
    "stack": CARRY,
    "obstacle_place": (*CARRY[:4], "around", *CARRY[4:]),
}


def make(task: str, region: Region = "in_distribution") -> tuple[BenchtopEnv, FSMExpert]:
    env = BenchtopEnv(TASKS[task](), EnvConfig(cameras=(), environment_state=True, region=region))
    return env, make_expert(env)


def _assert_phase_order(task: str, phases: list[str], order: tuple[str, ...]) -> None:
    """Reach and pick never revisit a phase. Push may re-aim: retreat then approach again."""
    assert phases[0] == order[0]
    if task == "push":
        legal = {("approach", "push"), ("push", "retreat"), ("retreat", "approach"), ("retreat", "settle")}
        for previous, nxt in itertools.pairwise(phases):
            assert (previous, nxt) in legal, phases
        return
    indexes = [order.index(phase) for phase in phases]
    assert indexes == sorted(indexes), phases
    assert len(indexes) == len(set(indexes))


def collapsed(phases: list[str]) -> list[str]:
    out: list[str] = []
    for phase in phases:
        if not out or out[-1] != phase:
            out.append(phase)
    return out


def run(
    env: BenchtopEnv, expert: FSMExpert, seed: int
) -> tuple[dict[str, Any], list[str], list[npt.NDArray[np.float32]]]:
    obs, info = env.reset(seed=seed)
    expert.reset(obs, info)
    phases = [expert.phase]
    actions: list[npt.NDArray[np.float32]] = []
    while True:
        phase = expert.phase
        action = expert.act(obs, info)
        if phase != phases[-1]:
            phases.append(phase)
        assert action.shape == (6,)
        assert action.dtype == np.float32
        assert np.all(np.isfinite(action))
        assert np.all(action >= LOW - 1e-3)
        assert np.all(action <= HIGH + 1e-3)
        actions.append(action)
        obs, _reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info, collapsed(phases), actions


@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize(("region", "seeds"), [("in_distribution", (0, 1, 2)), ("extrapolation", (0, 1))])
def test_the_expert_solves_fixed_seeds_and_phases_stay_in_order(
    task: str, region: Region, seeds: tuple[int, ...]
) -> None:
    env, expert = make(task, region)
    order = ORDER[task]
    try:
        for seed in seeds:
            info, phases, actions = run(env, expert, seed)
            assert info["is_success"], (task, region, seed, phases, info["stage"], info["metrics"])
            _assert_phase_order(task, phases, order)
            again, _, replay = run(env, expert, seed)
            assert again["metrics"] == info["metrics"]
            assert np.allclose(np.stack(actions), np.stack(replay))
    finally:
        env.close()


def test_reach_follows_the_observed_target_and_ignores_target_joints() -> None:
    """Corrupt `environment_state` and `target_joints`. The tip goes to the pose the expert was shown."""
    env, expert = make("reach")
    chain = so101_chain(env.model)
    try:
        obs, info = env.reset(seed=0)
        task = env.task_def
        assert isinstance(task, ReachTask)
        task.target_joints = (float("nan"),) * 6
        real = np.asarray(obs["environment_state"], dtype=np.float64).copy()
        horizontal = real[:2]
        toward = horizontal / np.linalg.norm(horizontal)
        fake = real.copy()
        fake[:2] = horizontal - 0.04 * toward
        shown = dict(obs)
        shown["environment_state"] = fake
        expert.reset(shown, info)
        action: npt.NDArray[np.float32] = np.zeros(6, dtype=np.float32)
        while True:
            action = expert.act(obs, info)
            obs, _reward, terminated, truncated, step_info = env.step(action)
            if terminated or truncated:
                break
        tip, _rotation = chain.site_pose(arm_radians(action))
        assert np.linalg.norm(tip - fake[:3]) < 2e-3
        assert np.linalg.norm(tip - real[:3]) > 0.03
        assert not step_info["is_success"]

        clean, clean_info = env.reset(seed=1)
        assert isinstance(env.task_def, ReachTask)
        env.task_def.target_joints = (float("nan"),) * 6
        expert.reset(clean, clean_info)
        while True:
            action = expert.act(clean, clean_info)
            clean, _reward, terminated, truncated, clean_info = env.step(action)
            if terminated or truncated:
                break
        assert clean_info["is_success"]
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(set(TASKS) - {"obstacle_place"}))
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_expert_success_rate_over_200_seeds(task: str, region: Region) -> None:
    """At least 190 of 200 seeds. The assertion lists every seed that failed."""
    env, expert = make(task, region)
    failures: list[tuple[int, str]] = []
    try:
        for seed in range(200):
            info, _phases, _actions = run(env, expert, seed)
            if not info["is_success"]:
                failures.append((seed, info["stage"] or "none"))
    finally:
        env.close()
    # Floor is the S18 acceptance: 95% of 200 seeds, in distribution and in the extrapolation ring.
    # Measured on 2026-12-01.
    # reach in-distribution 200/200; extrapolation 199/200, seed 153.
    # push in-distribution 198/200, seeds 83 and 130.
    # push extrapolation 193/200, seeds 31, 64, 81, 131, 157, 161 and 178.
    # pick_lift in-distribution 200/200; extrapolation 200/200.
    # Measured on 2026-12-02 (S19).
    # pick_place in-distribution 200/200; extrapolation 199/200, seed 167 (stage none: near the base the
    # wrist camera mount meets the shoulder and the descent stalls; PlaceOracle misses the same seed).
    # sort in-distribution 200/200; extrapolation 200/200.
    # stack in-distribution 200/200; extrapolation 200/200.
    wins = 200 - len(failures)
    assert wins >= 190, (task, region, f"{wins}/200", failures)
