# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`lesson/code/blends.py`: the scripted stand-ins mix the two route experts' commands as documented."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, ObstaclePlaceTask, PickPlaceTask

PROJECT: Final = Path(__file__).resolve().parents[1]


def _module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "p5_blends_under_test", PROJECT / "lesson" / "code" / "blends.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


blends: Final = _module()


@pytest.mark.parametrize("weight", [-0.1, 1.1, math.nan])
def test_a_weight_outside_0_to_1_is_refused_with_a_next_step(weight: float) -> None:
    with pytest.raises(ValueError, match=r"weight must be in \[0, 1\].*Next: Blend\(0\.5\)"):
        blends.Blend(weight)


def test_the_named_stand_ins_are_the_documented_weights() -> None:
    assert blends.AverageOfTwo().weight == 0.5
    assert blends.LeftOnly().weight == 1.0
    assert blends.Blend().weight == 0.5
    assert blends.Blend(0.0).weight == 0.0


def test_acting_before_bind_says_what_to_call() -> None:
    with pytest.raises(RuntimeError, match=r"Next: call bind\(env\)"):
        blends.Blend(0.3).act({}, {})


def test_another_task_is_refused() -> None:
    env = BenchtopEnv(PickPlaceTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        with pytest.raises(TypeError, match="needs an obstacle_place environment"):
            blends.Blend(0.5).bind(env)
    finally:
        env.close()


def test_each_step_mixes_the_two_experts_commands_where_they_disagree() -> None:
    # Regression: the old test compared one step after reset, where both routes give the same command, so
    # it passed whatever the weight was. Step until the routes split, then check the mix there.
    env = BenchtopEnv(ObstaclePlaceTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        policies = {"left": blends.LeftOnly(), "right": blends.Blend(0.0), "mix": blends.Blend(0.25)}
        obs, info = env.reset(seed=3)
        for policy in policies.values():
            policy.bind(env)
            policy.reset(obs, info)
        for _ in range(env.config.episode_length or 300):
            commands = {name: policy.act(obs, info) for name, policy in policies.items()}
            gap = float(np.max(np.abs(commands["left"].astype(np.float64) - commands["right"])))
            if gap > 1.0:
                break
            obs, _, terminated, truncated, info = env.step(commands["mix"])
            assert not terminated
            assert not truncated
        else:
            pytest.fail("the two route experts never disagreed by more than 1°")
    finally:
        env.close()
    assert commands["mix"].dtype == np.float32
    left, right = commands["left"].astype(np.float64), commands["right"].astype(np.float64)
    np.testing.assert_allclose(commands["mix"], 0.25 * left + 0.75 * right, atol=1e-4)
    assert float(np.max(np.abs(commands["mix"] - right))) > 0.2  # the weight visibly moved it off one route
