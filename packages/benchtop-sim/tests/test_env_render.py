# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`BenchtopEnv` with cameras: Gymnasium's full checker, pixel determinism and rendering in worker processes.

Needs an offscreen OpenGL context (`MUJOCO_GL=egl` or `osmesa`). Software rendering is slow (a few
frames per second for two cameras on llvmpipe), so episodes here are short.
"""

from __future__ import annotations

import functools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.so101 import HOME
from benchtop_sim.testing import make_probe_env, rollout_digests

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.render

ENV_ID = "benchtop-test/Probe-v0"
SIZE = (48, 64)
CONFIG = EnvConfig(image_size=SIZE, environment_state=True)
ACTIONS = np.array([[*HOME[:5], 100.0], [10.0, -40.0, 40.0, 20.0, 30.0, 50.0], list(HOME)], dtype=np.float32)


# Worker processes import their factory by name, and test modules are not importable under pytest's
# importlib mode, so the factory lives in `benchtop_sim.testing`.
make_probe = functools.partial(make_probe_env, CONFIG)


def rollout_pixels(env: BenchtopEnv, seed: int) -> list[str]:
    return rollout_digests(env, seed, list(ACTIONS))


def _is_open(env: BenchtopEnv) -> bool:
    return env._renderer.is_open


@pytest.fixture
def registered() -> Iterator[str]:
    gym.register(ENV_ID, entry_point=make_probe)
    try:
        yield ENV_ID
    finally:
        del gym.registry[ENV_ID]


@pytest.mark.filterwarnings("ignore:.*recommend using a symmetric and normalized space")
@pytest.mark.filterwarnings("ignore:.*Box observation space (minimum|maximum) value is")
def test_gymnasium_check_env_passes_with_cameras_and_render_modes(registered: str) -> None:
    env = gym.make(registered, render_mode="rgb_array")
    try:
        check_env(env.unwrapped)
    finally:
        env.close()


def test_pixel_observations_are_hwc_uint8_and_show_the_scene() -> None:
    env = make_probe()
    obs, _ = env.reset(seed=0)
    assert set(obs["pixels"]) == {"front", "wrist"}
    for image in obs["pixels"].values():
        assert image.dtype == np.uint8
        assert image.shape == (*SIZE, 3)
        assert image.std() > 5  # not a blank frame
    assert not np.array_equal(obs["pixels"]["front"], obs["pixels"]["wrist"])
    assert env.observation_space.contains(obs)
    env.close()


def test_same_seed_gives_bitwise_identical_pixels() -> None:
    first, second = make_probe(), make_probe()
    assert rollout_pixels(first, seed=4) == rollout_pixels(second, seed=4)
    assert rollout_pixels(first, seed=4) == rollout_pixels(first, seed=4)
    first.close()
    second.close()


def test_different_seeds_give_different_pixels() -> None:
    env = make_probe()
    a, _ = env.reset(seed=0)
    b, _ = env.reset(seed=1)
    assert not np.array_equal(a["pixels"]["front"], b["pixels"]["front"])
    env.close()


def test_render_returns_the_observed_frame() -> None:
    env = make_probe(render_mode="rgb_array")
    obs, _ = env.reset(seed=2)
    np.testing.assert_array_equal(env.render(), obs["pixels"]["front"])
    np.testing.assert_array_equal(env.render("wrist"), obs["pixels"]["wrist"])
    env.close()


def test_state_only_env_can_still_render_on_request() -> None:
    env = make_probe_env(EnvConfig(cameras=(), image_size=SIZE), render_mode="rgb_array")
    env.reset(seed=0)
    assert not _is_open(env)
    frame = env.render()
    assert frame is not None
    assert frame.shape == (*SIZE, 3)
    assert _is_open(env)
    env.close()
    assert not _is_open(env)


@pytest.mark.parametrize("context", ["spawn", "forkserver"])
def test_async_vector_env_renders_in_worker_processes(context: str) -> None:
    # The way LeRobot's async evaluation runs envs: one worker process per env, created from a factory.
    reference = [make_probe() for _ in range(2)]
    vector = gym.vector.AsyncVectorEnv([make_probe, make_probe], context=context)
    try:
        obs, _ = vector.reset(seed=[7, 8])
        expected = [env.reset(seed=seed)[0] for env, seed in zip(reference, (7, 8), strict=True)]
        _assert_same_rows(obs, expected)
        for action in ACTIONS:
            obs, *_ = vector.step(np.stack([action, action]))
            expected = [env.step(action)[0] for env in reference]
            _assert_same_rows(obs, expected)
    finally:
        vector.close()
        for env in reference:
            env.close()


def _assert_same_rows(batch: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    for i, row in enumerate(rows):
        for camera, image in row["pixels"].items():
            assert batch["pixels"][camera][i].tobytes() == image.tobytes()
        assert batch["agent_pos"][i].tobytes() == row["agent_pos"].tobytes()
        assert batch["environment_state"][i].tobytes() == row["environment_state"].tobytes()


def test_env_built_in_the_parent_renders_in_a_child_process() -> None:
    # Construction creates no GL context, so a constructed env can be sent (pickled) to a worker and
    # render there. (Forking a process that already holds GL contexts is unsafe, hence "spawn".)
    env = make_probe()
    assert not _is_open(env)
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        digests = pool.submit(rollout_digests, env, 3, list(ACTIONS)).result(timeout=300)
    assert digests == rollout_pixels(make_probe(), seed=3)
    env.close()
