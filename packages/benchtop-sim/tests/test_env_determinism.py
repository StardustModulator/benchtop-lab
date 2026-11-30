# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Seeded episodes repeat bit for bit: in one process, across instances and across processes."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.env import EnvConfig
from benchtop_sim.so101 import HOME
from benchtop_sim.testing import make_probe_env, make_reach_env, rollout_digests
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN

STATE = EnvConfig(cameras=(), environment_state=True, episode_length=300)


def _random_actions(steps: int, seed: int = 99) -> list[npt.NDArray[np.float32]]:
    rng = np.random.default_rng(seed)
    return [a.astype(np.float32) for a in rng.uniform(LEROBOT_MIN, LEROBOT_MAX, size=(steps, 6))]


FACTORIES = {"probe": make_probe_env, "reach": make_reach_env}


def _digests_for_seeds(seeds: list[int], steps: int, task: str = "probe") -> list[list[str]]:
    env = FACTORIES[task](STATE)
    actions = _random_actions(steps)
    return [rollout_digests(env, seed, actions) for seed in seeds]


@pytest.mark.parametrize("task", sorted(FACTORIES))
def test_digests_repeat_for_a_seed_and_differ_between_seeds(task: str) -> None:
    make = FACTORIES[task]
    env = make(STATE)
    actions = _random_actions(10)
    first = rollout_digests(env, 1, actions)
    assert len(first) == 11
    assert rollout_digests(make(STATE), 1, actions) == first
    assert rollout_digests(env, 2, actions)[0] != first[0]
    # Reusing an environment (and the task's per-episode state and caches) changes nothing.
    assert rollout_digests(env, 1, actions) == first


def test_digests_stop_when_the_episode_ends() -> None:
    env = make_probe_env(EnvConfig(cameras=(), episode_length=4))
    assert len(rollout_digests(env, 0, [np.array(HOME, dtype=np.float32)] * 10)) == 5
    opening = [np.array([*HOME[:5], 100.0], dtype=np.float32)] * 60
    assert len(rollout_digests(make_probe_env(STATE), 0, opening)) < 60  # success ends it early


_CHILD = """
import json, sys
import numpy as np
import numpy.typing as npt
from benchtop_sim.env import EnvConfig
from benchtop_sim.testing import make_probe_env, make_reach_env, rollout_digests
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN
seeds, steps, task = json.loads(sys.argv[1])
rng = np.random.default_rng(99)
actions = [a.astype(np.float32) for a in rng.uniform(LEROBOT_MIN, LEROBOT_MAX, size=(steps, 6))]
make = {"probe": make_probe_env, "reach": make_reach_env}[task]
env = make(EnvConfig(cameras=(), environment_state=True, episode_length=300))
print(json.dumps([rollout_digests(env, seed, actions) for seed in seeds]))
"""


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(FACTORIES))
def test_full_episodes_repeat_bit_for_bit_in_a_fresh_interpreter(task: str) -> None:
    # A new interpreter builds its own model and shares no state with this one: same seeds, same bits.
    seeds = list(range(40))
    steps = 300  # ten seconds at 30 fps
    here = _digests_for_seeds(seeds, steps, task)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps([seeds, steps, task])],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    assert json.loads(result.stdout) == here
    assert len({run[0] for run in here}) == len(seeds)
