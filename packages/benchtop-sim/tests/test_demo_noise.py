# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""DART-style noise in demonstrations (S38, ADR-048): the arm executes a disturbed target, the frame keeps
the expert's clean one, reproducibly per seed."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, make_expert, make_task
from benchtop_sim.demo import ACTION, STATE, EpisodeRun, record_episode
from benchtop_sim.demo_noise import ActionNoise

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def reach() -> Iterator[BenchtopEnv]:
    env = BenchtopEnv(make_task("reach"), EnvConfig(cameras=(), environment_state=True))
    yield env
    env.close()


def _draws(noise: ActionNoise, seed: int, steps: int) -> np.ndarray[Any, Any]:
    sequence = noise.sequence(seed)
    return np.stack([sequence.next() for _ in range(steps)])


def test_the_disturbance_is_reproducible_per_seed_and_never_touches_the_gripper() -> None:
    noise = ActionNoise(std_deg=1.5, correlation=0.9)
    a, b, c = _draws(noise, 4, 50), _draws(noise, 4, 50), _draws(noise, 5, 50)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == (50, 6)
    assert np.all(a[:, 5] == 0.0)
    assert np.all(a[:, :5] != 0.0)


@pytest.mark.parametrize("correlation", [0.0, 0.9])
def test_every_step_has_the_requested_spread_and_correlation(correlation: float) -> None:
    noise = ActionNoise(std_deg=2.0, correlation=correlation)
    # Many short episodes: the spread at each step, and the lag-1 correlation, across seeds.
    draws = np.stack([_draws(noise, seed, 12) for seed in range(2000)])[:, :, :5]
    for step in (0, 11):
        assert np.std(draws[:, step]) == pytest.approx(2.0, rel=0.05)
    lag1 = np.corrcoef(draws[:, 5].ravel(), draws[:, 6].ravel())[0, 1]
    assert lag1 == pytest.approx(correlation, abs=0.05)


def test_no_noise_is_inactive() -> None:
    assert not ActionNoise().active
    assert ActionNoise(std_deg=0.1).active


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"std_deg": -0.1}, "std_deg"),
        ({"std_deg": math.nan}, "std_deg"),
        ({"std_deg": math.inf}, "std_deg"),
        ({"std_deg": 1.0, "correlation": 1.0}, "correlation"),
        ({"std_deg": 1.0, "correlation": -0.1}, "correlation"),
    ],
)
def test_bad_settings_are_refused(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ActionNoise(**kwargs)


def test_a_bad_seed_is_refused() -> None:
    with pytest.raises(ValueError, match="seed"):
        ActionNoise(std_deg=1.0).sequence(-1)


def test_frames_keep_the_clean_target_while_the_arm_executes_the_disturbed_one(reach: BenchtopEnv) -> None:
    hold = np.asarray(reach.reset(seed=0)[0]["agent_pos"], np.float32)
    push = np.array([6.0, -6.0, 6.0, -6.0, 6.0, 0.0], np.float32)

    def run(disturbance: np.ndarray[Any, Any] | None) -> tuple[list[dict[str, Any]], np.ndarray[Any, Any]]:
        frames: list[dict[str, Any]] = []
        episode = EpisodeRun(reach, seed=0)
        for _ in range(10):
            episode.step(hold, frames.append, disturbance=disturbance)
        return frames, np.asarray(episode.obs["agent_pos"])

    clean_frames, clean_end = run(None)
    pushed_frames, pushed_end = run(push)
    for frame in pushed_frames:
        np.testing.assert_array_equal(frame[ACTION], hold)  # the label is the controller's target
    # The arm followed the disturbed target: the measured joints moved towards hold + push.
    moved = pushed_end - clean_end
    assert np.all(moved[:5] * push[:5] > 0)
    assert abs(moved[5]) < 0.5
    np.testing.assert_array_equal(clean_frames[0][STATE], pushed_frames[0][STATE])


def test_a_noisy_recording_is_reproducible_and_differs_from_the_clean_one(reach: BenchtopEnv) -> None:
    def run(noise: ActionNoise | None) -> tuple[str, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        frames: list[dict[str, Any]] = []
        summary = record_episode(reach, make_expert(reach), seed=3, sink=frames.append, noise=noise)
        return summary.outcome, np.stack([f[STATE] for f in frames]), np.stack([f[ACTION] for f in frames])

    noise = ActionNoise(std_deg=1.0, correlation=0.9)
    clean, noisy, again = run(None), run(noise), run(noise)
    zero = run(ActionNoise(std_deg=0.0))
    np.testing.assert_array_equal(noisy[1], again[1])
    np.testing.assert_array_equal(zero[1], clean[1])  # zero noise is exactly the clean recording
    assert clean[0] == "success"
    assert not np.array_equal(noisy[1][: len(clean[1])][1:], clean[1][: len(noisy[1])][1:])


@pytest.mark.parametrize("bad", [np.zeros(5), np.full(6, np.nan)])
def test_a_malformed_disturbance_is_refused_with_its_own_message(reach: BenchtopEnv, bad: Any) -> None:
    hold = np.asarray(reach.reset(seed=0)[0]["agent_pos"], np.float32)
    episode = EpisodeRun(reach, seed=0)
    frames: list[dict[str, Any]] = []
    with pytest.raises(ValueError, match="A disturbance must be 6 finite joint offsets"):
        episode.step(hold, frames.append, disturbance=bad)
