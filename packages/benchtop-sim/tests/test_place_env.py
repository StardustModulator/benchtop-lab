# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`pick_place` and `sort` in the environment: the oracle solves them, moving the wrong cube fails `sort`,
random policies do not succeed, stages progress in order, episodes are deterministic per seed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim import JOINT_LIMITS, BenchtopEnv, EnvConfig, PickLiftTask, PickPlaceTask, SortTask
from benchtop_sim.oracles import PlaceOracle
from benchtop_sim.tasks.sort import SORT_COLOURS, SORT_CUBES
from benchtop_sim.testing import rollout_digests

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchtop_sim.regions import Region

TASKS: dict[str, type[PickPlaceTask] | type[SortTask]] = {"pick_place": PickPlaceTask, "sort": SortTask}
LOW = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
HIGH = np.array([limit.lerobot_max for limit in JOINT_LIMITS])


def make(task: str, region: Region = "in_distribution") -> BenchtopEnv:
    return BenchtopEnv(TASKS[task](), EnvConfig(cameras=(), region=region))


def run_oracle(
    env: BenchtopEnv, seed: int, cube: str | None = None
) -> tuple[dict[str, Any], list[str], list[Any]]:
    obs, _ = env.reset(seed=seed)
    oracle = PlaceOracle(env, cube=cube)
    oracle.reset(obs)
    stages, actions = [], []
    while True:
        action = oracle.act(obs)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        stages.append(info["stage"])
        if terminated or truncated:
            return info, stages, actions


@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize(("region", "seeds"), [("in_distribution", (0, 1, 2)), ("extrapolation", (0, 1))])
def test_the_oracle_solves_the_task_and_stages_progress_in_order(
    task: str, region: Region, seeds: tuple[int, ...]
) -> None:
    env = make(task, region)
    order = ("", *env.task_def.stages)
    for seed in seeds:
        info, stages, _ = run_oracle(env, seed)
        assert info["is_success"], (task, region, seed, info)
        indices = [order.index(stage) for stage in stages]
        assert indices == sorted(indices), "the furthest stage never goes back"
        assert set(stages) == set(order), "every stage is reached on the way"
        assert info["metrics"]["success"] == 1.0
        assert info["metrics"]["drops"] == 0.0
        assert info["metrics"]["final_object_error_m"] < 0.03
        assert 0.0 < info["metrics"]["time_to_success"] < env.task_def.episode_length / 30
        if task == "sort":
            target = env.task_def.target  # type: ignore[attr-defined]
            assert info["metrics"]["wrong_object"] == 0.0
            assert [info["metrics"][f"{c}_in_box"] for c in SORT_COLOURS] == [
                float(c == target) for c in SORT_COLOURS
            ]
    env.close()


def test_putting_the_wrong_cube_in_the_box_fails_sort_and_names_the_cube() -> None:
    env = make("sort")
    env.reset(seed=4)
    target = env.task_def.target  # type: ignore[attr-defined]
    wrong = next(c for c in SORT_COLOURS if c != target)
    info, stages, _ = run_oracle(env, seed=4, cube=SORT_CUBES[wrong].name)
    assert not info["is_success"]
    assert info["metrics"]["wrong_object"] == 1.0
    assert info["metrics"][f"{wrong}_in_box"] == 1.0
    assert info["metrics"][f"{target}_in_box"] == 0.0
    assert "grasp" not in stages  # grasping another cube is not the grasp stage
    env.close()


@pytest.mark.parametrize("task", sorted(TASKS))
def test_an_episode_is_deterministic_per_seed(task: str) -> None:
    env = make(task)
    info, _, actions = run_oracle(env, seed=5)
    twin = make(task)
    assert rollout_digests(env, 5, actions) == rollout_digests(twin, 5, actions)
    again, _, _ = run_oracle(twin, seed=5)
    assert again["metrics"] == info["metrics"]
    env.close()
    twin.close()


@pytest.mark.parametrize("task", sorted(TASKS))
def test_doing_nothing_never_succeeds(task: str) -> None:
    env = make(task)
    obs, _ = env.reset(seed=0)
    hold = obs["agent_pos"].copy()
    for _ in range(env.task_def.episode_length):
        obs, _, terminated, truncated, info = env.step(hold)
        if terminated or truncated:
            break
    assert truncated
    assert not info["is_success"]
    assert info["stage"] == ""
    env.close()


def test_the_oracle_refuses_other_tasks() -> None:
    env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=()))
    with pytest.raises(TypeError, match="PickPlaceTask or SortTask"):
        PlaceOracle(env)
    env.close()


def uniform_policy(rng: np.random.Generator) -> Callable[[Any], Any]:
    """A fresh uniform random joint target every step."""
    return lambda _obs: rng.uniform(LOW, HIGH).astype(np.float32)


def random_walk_policy(rng: np.random.Generator) -> Callable[[Any], Any]:
    """Joint targets that wander from the current position by up to 5 degrees (5 gripper points) a step."""
    return lambda obs: np.clip(obs + rng.uniform(-5.0, 5.0, size=6), LOW, HIGH).astype(np.float32)


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize("factory", [uniform_policy, random_walk_policy], ids=["uniform", "random_walk"])
def test_random_policies_succeed_less_than_two_percent_of_the_time(
    task: str, factory: Callable[..., Any]
) -> None:
    env = make(task)
    rng = np.random.default_rng(1234)
    wins = 0
    for seed in range(100):
        obs, _ = env.reset(seed=10_000 + seed)
        policy = factory(rng)
        while True:
            obs, _, terminated, truncated, info = env.step(policy(obs["agent_pos"]))
            if terminated or truncated:
                break
        wins += bool(info["is_success"])
    env.close()
    assert wins / 100 < 0.02, (task, wins)


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_the_oracle_solves_nearly_every_seed(task: str, region: Region) -> None:
    env = make(task, region)
    wins = sum(bool(run_oracle(env, seed)[0]["is_success"]) for seed in range(100))
    env.close()
    # Measured in S12 over seeds 0-199: pick_place 200/200 in distribution and 199/200 in the extrapolation
    # ring (seed 167: cube at the ring's inner edge, the grasp misses); sort 200/200 in both regions.
    assert wins >= (99 if region == "extrapolation" and task == "pick_place" else 100), (task, region, wins)
