# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`push` and `pick_lift` in the environment: oracles solve them, random policies do not, stages progress
in order, episodes are deterministic per seed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim import JOINT_LIMITS, BenchtopEnv, EnvConfig, PickLiftTask, PushTask
from benchtop_sim.oracles import PickLiftOracle, PushOracle
from benchtop_sim.testing import rollout_digests

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchtop_sim.regions import Region

FloatArray = Any  # numpy arrays of any float dtype; kept loose for the policy lambdas

ORACLES: dict[str, tuple[type[PushTask] | type[PickLiftTask], Any]] = {
    "push": (PushTask, PushOracle),
    "pick_lift": (PickLiftTask, PickLiftOracle),
}
LOW = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
HIGH = np.array([limit.lerobot_max for limit in JOINT_LIMITS])


def make(task: str, region: Region = "in_distribution") -> tuple[BenchtopEnv, Any]:
    task_cls, oracle_cls = ORACLES[task]
    env = BenchtopEnv(task_cls(), EnvConfig(cameras=(), region=region))
    return env, oracle_cls(env)


Run = tuple[dict[str, Any], list[str], list[FloatArray]]


def run_oracle(env: BenchtopEnv, oracle: Any, seed: int) -> Run:
    obs, _ = env.reset(seed=seed)
    oracle.reset(obs)
    stages, actions = [], []
    while True:
        action = oracle.act(obs)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        stages.append(info["stage"])
        if terminated or truncated:
            return info, stages, actions


@pytest.mark.parametrize("task", sorted(ORACLES))
@pytest.mark.parametrize(("region", "seeds"), [("in_distribution", (0, 1, 2)), ("extrapolation", (0, 1))])
def test_the_oracle_solves_the_task_and_stages_progress_in_order(
    task: str, region: Region, seeds: tuple[int, ...]
) -> None:
    env, oracle = make(task, region)
    order = ("", *env.task_def.stages)
    for seed in seeds:
        info, stages, _ = run_oracle(env, oracle, seed)
        assert info["is_success"], (task, region, seed, info)
        assert stages[-1] == env.task_def.stages[-1]
        indices = [order.index(stage) for stage in stages]
        assert indices == sorted(indices), "the furthest stage never goes back"
        assert set(stages) == set(order), "every stage is reached on the way"
        assert info["metrics"]["success"] == 1.0
        assert 0.0 < info["metrics"]["time_to_success"] < env.task_def.episode_length / 30
    env.close()


@pytest.mark.parametrize("task", sorted(ORACLES))
def test_an_episode_is_deterministic_per_seed(task: str) -> None:
    env, oracle = make(task)
    info, _, actions = run_oracle(env, oracle, seed=5)
    twin, _ = make(task)
    assert rollout_digests(env, 5, actions) == rollout_digests(twin, 5, actions)
    again, _, _ = run_oracle(twin, ORACLES[task][1](twin), seed=5)
    assert again["metrics"] == info["metrics"]
    first, _ = env.reset(seed=6)
    other, _ = twin.reset(seed=7)
    assert not np.array_equal(first["agent_pos"], other["agent_pos"])
    env.close()
    twin.close()


@pytest.mark.parametrize("task", sorted(ORACLES))
def test_doing_nothing_never_succeeds(task: str) -> None:
    env, _ = make(task)
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        hold = obs["agent_pos"].copy()
        for _ in range(env.task_def.episode_length):
            obs, _, terminated, truncated, info = env.step(hold)
            if terminated or truncated:
                break
        assert truncated
        assert not info["is_success"]
        assert info["stage"] == ""
    env.close()


def uniform_policy(rng: np.random.Generator) -> Callable[[FloatArray], FloatArray]:
    """A fresh uniform random joint target every step."""
    return lambda _obs: rng.uniform(LOW, HIGH).astype(np.float32)


def random_walk_policy(rng: np.random.Generator) -> Callable[[FloatArray], FloatArray]:
    """Joint targets that wander from the current position by up to 5 degrees (5 gripper points) a step."""
    return lambda obs: np.clip(obs + rng.uniform(-5.0, 5.0, size=6), LOW, HIGH).astype(np.float32)


def random_success_rate(task: str, factory: Callable[..., Any], episodes: int) -> float:
    env, _ = make(task)
    rng = np.random.default_rng(1234)
    wins = 0
    for seed in range(episodes):
        obs, _ = env.reset(seed=10_000 + seed)
        policy = factory(rng)
        while True:
            obs, _, terminated, truncated, info = env.step(policy(obs["agent_pos"]))
            if terminated or truncated:
                break
        wins += bool(info["is_success"])
    env.close()
    return wins / episodes


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(ORACLES))
@pytest.mark.parametrize("factory", [uniform_policy, random_walk_policy], ids=["uniform", "random_walk"])
def test_random_policies_succeed_less_than_two_percent_of_the_time(
    task: str, factory: Callable[..., Any]
) -> None:
    assert random_success_rate(task, factory, episodes=100) < 0.02


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(ORACLES))
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_the_oracle_solves_nearly_every_seed(task: str, region: Region) -> None:
    env, oracle = make(task, region)
    wins = sum(bool(run_oracle(env, oracle, seed)[0]["is_success"]) for seed in range(100))
    env.close()
    # Measured in S11 over 200 seeds: pick_lift 200/200 in both regions; push 199/200 in distribution and
    # 194/200 in the extrapolation ring (the push oracle runs out of time after several re-aims).
    floor = 100 if task == "pick_lift" else (97 if region == "in_distribution" else 92)
    assert wins >= floor, (task, region, wins)


def test_oracles_refuse_other_tasks() -> None:
    push_env, _ = make("push")
    lift_env, _ = make("pick_lift")
    with pytest.raises(TypeError, match="PickLiftTask"):
        PickLiftOracle(push_env)
    with pytest.raises(TypeError, match="PushTask"):
        PushOracle(lift_env)
    push_env.close()
    lift_env.close()
