# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`stack` and `obstacle_place` in the environment: the oracles solve them (by both routes, with the route
detected), stages progress in order, episodes are deterministic per seed, random policies do not succeed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim import JOINT_LIMITS, BenchtopEnv, EnvConfig, ObstaclePlaceTask, PickLiftTask, StackTask
from benchtop_sim.carry_oracles import ObstacleOracle, StackOracle
from benchtop_sim.route import ROUTE_CODES, route_name
from benchtop_sim.testing import rollout_digests

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchtop_sim.regions import Region

TASKS: dict[str, type[StackTask] | type[ObstaclePlaceTask]] = {
    "stack": StackTask,
    "obstacle_place": ObstaclePlaceTask,
}
LOW = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
HIGH = np.array([limit.lerobot_max for limit in JOINT_LIMITS])


def make(task: str, region: Region = "in_distribution") -> BenchtopEnv:
    return BenchtopEnv(TASKS[task](), EnvConfig(cameras=(), region=region))


def run_oracle(
    env: BenchtopEnv, seed: int, side: str = "left"
) -> tuple[dict[str, Any], list[str], list[Any]]:
    obs, _ = env.reset(seed=seed)
    oracle = StackOracle(env) if env.task == "stack" else ObstacleOracle(env, side=side)  # type: ignore[arg-type]
    oracle.reset(obs)
    stages, actions = [], []
    while True:
        action = oracle.act(obs)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        stages.append(info["stage"])
        if terminated or truncated:
            return info, stages, actions


def check_solved(env: BenchtopEnv, info: dict[str, Any], stages: list[str]) -> None:
    order = ("", *env.task_def.stages)
    assert info["is_success"], info
    indices = [order.index(stage) for stage in stages]
    assert indices == sorted(indices), "the furthest stage never goes back"
    assert set(stages) == set(order), "every stage is reached on the way"
    assert info["metrics"]["drops"] == 0.0
    assert 0.0 < info["metrics"]["time_to_success"] < env.task_def.episode_length / 30


@pytest.mark.parametrize(("region", "seeds"), [("in_distribution", (0, 1, 2)), ("extrapolation", (0, 1))])
def test_the_stack_oracle_stacks_square(region: Region, seeds: tuple[int, ...]) -> None:
    env = make("stack", region)
    for seed in seeds:
        info, stages, _ = run_oracle(env, seed)
        check_solved(env, info, stages)
        assert info["metrics"]["final_object_error_m"] < 0.01
        assert info["metrics"]["base_displacement_m"] < 0.005
    env.close()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    ("region", "seed"), [("in_distribution", 0), ("in_distribution", 1), ("extrapolation", 2)]
)
def test_the_obstacle_oracle_goes_round_either_end_and_the_route_says_which(
    side: str, region: Region, seed: int
) -> None:
    env = make("obstacle_place", region)
    info, stages, _ = run_oracle(env, seed, side)
    check_solved(env, info, stages)
    assert route_name(info["metrics"]["route"]) == side
    assert env.task_def.route == side  # type: ignore[attr-defined]
    assert info["metrics"]["collisions_with_obstacle"] == 0.0
    assert info["metrics"]["final_object_error_m"] < 0.02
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
    if task == "obstacle_place":
        assert info["metrics"]["route"] == ROUTE_CODES["none"]
        assert info["metrics"]["collisions_with_obstacle"] == 0.0
    env.close()


def test_the_oracles_refuse_other_tasks_and_sides() -> None:
    env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=()))
    with pytest.raises(TypeError, match="StackTask"):
        StackOracle(env)
    with pytest.raises(TypeError, match="ObstaclePlaceTask"):
        ObstacleOracle(env)
    env.close()
    obstacle = make("obstacle_place")
    with pytest.raises(ValueError, match="'left' or 'right'"):
        ObstacleOracle(obstacle, side="over")  # type: ignore[arg-type]
    obstacle.close()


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
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_the_stack_oracle_solves_every_seed(region: Region) -> None:
    env = make("stack", region)
    wins = sum(bool(run_oracle(env, seed)[0]["is_success"]) for seed in range(100))
    env.close()
    assert wins == 100, (region, wins)


@pytest.mark.slow
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_the_obstacle_oracle_solves_every_seed_by_its_route_without_touching_the_wall(
    side: str, region: Region
) -> None:
    env = make("obstacle_place", region)
    wrong = []
    for seed in range(100):
        info, _, _ = run_oracle(env, seed, side)
        metrics = info["metrics"]
        if (
            not info["is_success"]
            or route_name(metrics["route"]) != side
            or metrics["collisions_with_obstacle"]
        ):
            wrong.append(seed)
    env.close()
    assert not wrong, (side, region, wrong)
