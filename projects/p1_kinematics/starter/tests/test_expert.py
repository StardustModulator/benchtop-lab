# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Your PickLiftFSM keeps the grader's contract and picks up the cube on a few practice seeds (chapter 5).

Run from projects/p1_kinematics:  uv run pytest starter/tests -q
The seeds here come from the `val` split, never the exam's.
"""

from collections.abc import Iterator

import numpy as np
import pytest
from p1.expert import PickLiftFSM

from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask
from benchtop_sim.splits import VAL_START

VAL_SEEDS = (VAL_START, VAL_START + 1, VAL_START + 2)  # the first three practice seeds


@pytest.fixture(scope="module")
def env() -> Iterator[BenchtopEnv]:
    env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=(), environment_state=True))
    yield env
    env.close()


def play(env: BenchtopEnv, expert: PickLiftFSM, seed: int) -> tuple[bool, list[np.ndarray]]:
    """One episode as the grader plays it: reset, then act until the task ends it."""
    obs, info = env.reset(seed=seed)
    expert.reset(obs, info)
    actions = []
    for _ in range(PickLiftTask().episode_length):
        action = np.asarray(expert.act(obs, info), dtype=np.float32)  # as the grader sends it
        actions.append(action.astype(float))
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return bool(info["is_success"]), actions


def test_act_returns_six_finite_targets(env: BenchtopEnv) -> None:
    expert = PickLiftFSM()  # the grader passes no arguments
    expert.bind(env)
    obs, info = env.reset(seed=VAL_SEEDS[0])
    expert.reset(obs, info)
    action = np.asarray(expert.act(obs, info), dtype=float)
    assert action.shape == (6,)
    assert np.all(np.isfinite(action))
    assert 0.0 <= action[5] <= 100.0, "the gripper is 0 (closed) to 100 (open)"


def test_reset_forgets_the_previous_episode(env: BenchtopEnv) -> None:
    expert = PickLiftFSM()
    expert.bind(env)
    _, first = play(env, expert, VAL_SEEDS[0])
    play(env, expert, VAL_SEEDS[1])
    _, again = play(env, expert, VAL_SEEDS[0])
    assert len(first) == len(again)
    np.testing.assert_allclose(first, again, err_msg="the same seed after reset() must give the same actions")


@pytest.mark.parametrize("seed", VAL_SEEDS)
def test_the_expert_picks_up_the_cube(env: BenchtopEnv, seed: int) -> None:
    expert = PickLiftFSM()
    expert.bind(env)
    success, actions = play(env, expert, seed)
    assert success, (
        f"seed {seed}: no lift after {len(actions)} steps; watch it with practice.yaml (chapter 5)"
    )
