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


def test_one_step_mixes_the_two_experts_commands() -> None:
    env = BenchtopEnv(ObstaclePlaceTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        commands = {}
        for name, policy in {
            "left": blends.LeftOnly(),
            "right": blends.Blend(0.0),
            "mix": blends.Blend(0.25),
        }.items():
            policy.bind(env)
            obs, info = env.reset(seed=3)
            policy.reset(obs, info)
            commands[name] = np.asarray(policy.act(obs, info), dtype=np.float64)
    finally:
        env.close()
    assert commands["mix"].dtype == np.float64
    np.testing.assert_allclose(commands["mix"], 0.25 * commands["left"] + 0.75 * commands["right"], atol=1e-4)
