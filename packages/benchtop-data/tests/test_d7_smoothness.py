# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D7 · Action smoothness: spikes, jumps and jitter are caught; fast smooth motion, gripper steps and a still
arm's sensor noise are not."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_data import DoctorConfig, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks.smoothness import jitter_index, midpoint_residual
from benchtop_data.synthetic import replace_episode, synthetic_dataset


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(12, seed=5)


def _findings(dataset: DoctorDataset) -> list[Finding]:
    return list(run_checks(dataset, only=["D7"]).findings)


def _edit(
    dataset: DoctorDataset, position: int, frames: slice, joint: int | slice, delta: float
) -> DoctorDataset:
    action = dataset.episodes[position].values["action"].copy()
    action[frames, joint] += delta
    return replace_episode(dataset, position, action=action)


def _noisy(dataset: DoctorDataset, position: int, sigma: float, seed: int = 0) -> DoctorDataset:
    action = dataset.episodes[position].values["action"].copy()
    action[:, :5] += np.random.default_rng(seed).normal(0, sigma, (len(action), 5))
    return replace_episode(dataset, position, action=action)


def test_clean_dataset_passes(clean: DoctorDataset) -> None:
    assert _findings(clean) == []


def test_a_one_frame_spike_is_found(clean: DoctorDataset) -> None:
    findings = _findings(_edit(clean, 4, slice(40, 41), 1, 25.0))
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "Spikes or jumps in the action", (4,))
    ]
    assert "1 one-frame spike or jump in episode 4" in findings[0].detail
    assert "shoulder_lift.pos 25" in findings[0].detail
    assert "frame 40" in findings[0].detail
    assert "lerobot-edit-dataset" in findings[0].fix


def test_a_jump_counts_once(clean: DoctorDataset) -> None:
    findings = _findings(_edit(clean, 2, slice(30, None), 0, 30.0))
    assert [f.title for f in findings] == ["Spikes or jumps in the action"]
    assert findings[0].detail.startswith("1 one-frame spike or jump in episode 2")


def test_spikes_in_several_episodes_are_counted(clean: DoctorDataset) -> None:
    dataset = _edit(_edit(clean, 1, slice(20, 21), 0, -40.0), 7, slice(50, 51), 3, 15.0)
    dataset = _edit(dataset, 7, slice(70, 71), 2, 12.0)
    (finding,) = _findings(dataset)
    assert finding.episodes == (1, 7)
    assert finding.detail.startswith("3 one-frame spikes or jumps in episodes 1 and 7")
    assert "shoulder_pan.pos 40" in finding.detail


@pytest.mark.parametrize(
    ("joint", "delta"),
    [
        (1, 6.0),  # below spike_deg
        (5, 60.0),  # the gripper's open/close steps are D8's business
    ],
)
def test_small_bumps_and_gripper_steps_are_not_spikes(clean: DoctorDataset, joint: int, delta: float) -> None:
    assert _findings(_edit(clean, 4, slice(40, 41), joint, delta)) == []


def test_a_fast_smooth_motion_is_not_a_spike(clean: DoctorDataset) -> None:
    """A 90° min-jerk swing in half a second (12° a frame at its fastest) is fast but smooth."""
    episode = clean.episodes[3]
    action = episode.values["action"].copy()
    tau = np.linspace(0.0, 1.0, 15)
    action[30:45, 0] += 90.0 * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    action[45:, 0] += 90.0
    assert _findings(replace_episode(clean, 3, action=action)) == []


def test_jittery_actions_are_found(clean: DoctorDataset) -> None:
    findings = _findings(_noisy(clean, 5, 2.0))
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "Jittery actions", (5,))
    ]
    assert "above the limit of 0.7" in findings[0].detail


def test_an_episode_jerkier_than_the_rest_is_found(clean: DoctorDataset) -> None:
    findings = _findings(_noisy(clean, 6, 0.15))
    assert [(f.title, f.episodes) for f in findings] == [("Episodes jerkier than the rest", (6,))]
    assert "against a median below 0.005 (the others are smooth)" in findings[0].detail


def test_an_outlier_among_noisy_episodes_is_compared_with_their_median(clean: DoctorDataset) -> None:
    dataset = clean
    for position in range(len(clean.episodes)):
        dataset = _noisy(dataset, position, 0.04 if position != 6 else 0.15, seed=position)
    config = DoctorConfig.model_validate({"smoothness": {"min_noise_deg": 0}})  # count even tiny noise
    findings = list(run_checks(dataset, only=["D7"], config=config).findings)
    assert [(f.title, f.episodes) for f in findings] == [("Episodes jerkier than the rest", (6,))]
    assert " times)." in findings[0].detail


def test_uniform_mild_noise_is_not_an_outlier(clean: DoctorDataset) -> None:
    dataset = clean
    for position in range(len(clean.episodes)):
        dataset = _noisy(dataset, position, 0.05, seed=position)
    assert _findings(dataset) == []


def test_relative_outliers_need_enough_episodes() -> None:
    few = synthetic_dataset(4, seed=5)
    assert _findings(_noisy(few, 1, 0.1)) == []


def test_a_still_arms_noise_is_not_jitter(clean: DoctorDataset) -> None:
    episode = clean.episodes[0]
    still = np.repeat(episode.values["action"][:1], episode.length, axis=0)
    still = still + np.random.default_rng(1).normal(0, 0.05, still.shape)
    assert _findings(replace_episode(clean, 0, action=still)) == []


def test_episodes_with_nan_are_left_to_d1(clean: DoctorDataset) -> None:
    dataset = _edit(clean, 4, slice(40, 41), 1, 25.0)
    action = dataset.episodes[4].values["action"].copy()
    action[3, 0] = np.nan
    assert _findings(replace_episode(dataset, 4, action=action)) == []


def test_other_robots_use_relative_units(clean: DoctorDataset) -> None:
    scaled = replace(clean, robot_type="koch_follower")
    episodes = tuple(
        replace(e, values=MappingProxyType({name: array / 100.0 for name, array in e.values.items()}))
        for e in scaled.episodes
    )
    scaled = replace(scaled, episodes=episodes)
    assert _findings(scaled) == []
    (finding,) = _findings(_edit(scaled, 4, slice(40, 41), 1, 0.25))
    assert finding.episodes == (4,)
    assert "shoulder_lift.pos 0.2" in finding.detail  # no degree sign: units unknown
    assert "°" not in finding.detail


def test_skipped_without_arm_joints(clean: DoctorDataset) -> None:
    from benchtop_core.compat import FeatureSpec

    features = dict(clean.features)
    features["action"] = FeatureSpec(dtype="float32", shape=(1,), names=("gripper",))
    episodes = tuple(
        replace(e, values=MappingProxyType({**e.values, "action": e.values["action"][:, 5:]}))
        for e in clean.episodes
    )
    dataset = replace(clean, features=MappingProxyType(features), episodes=episodes, robot_type="other")
    report = run_checks(dataset, only=["D7"])
    assert report.checks[0].status == "skipped"
    assert report.checks[0].skipped_reason == "action has no arm joints, only a gripper (see D8)"


def test_midpoint_residual_and_jitter_index() -> None:
    spike = np.zeros((7, 1))
    spike[3] = 4.0
    assert midpoint_residual(spike)[:, 0].tolist() == [0.0, -2.0, 4.0, -2.0, 0.0]
    noise = np.random.default_rng(0).normal(0, 1, (20_000, 3))
    assert jitter_index(noise) == pytest.approx(1.0, abs=0.03)
    smooth = np.sin(np.linspace(0, 6, 300))[:, None]
    index = jitter_index(smooth)
    assert index is not None
    assert index < 0.01
    assert jitter_index(np.zeros((10, 2))) is None
    assert jitter_index(np.zeros((3, 2))) is None


def test_one_glitch_on_several_joints_counts_once(clean: DoctorDataset) -> None:
    """Review S32: a glitch that hits all five arm joints in one frame was counted five times."""
    (finding,) = _findings(_edit(clean, 1, slice(40, 41), slice(0, 5), 30.0))
    assert finding.detail.startswith("1 one-frame spike or jump in episode 1.")
    assert "a one-frame spike of that size, or a jump of twice that" in finding.detail


def test_encoder_flicker_on_a_still_arm_is_not_jitter(clean: DoctorDataset) -> None:
    """Review S32: one-step flicker (0.088°, an STS3215 encoder step) on a still arm looked jerky."""
    tick = 360 / 4096
    rng = np.random.default_rng(3)
    dataset = clean
    for position, episode in enumerate(clean.episodes):
        action = np.round(episode.values["action"] / tick) * tick
        frames = len(action)
        hold = np.repeat(action[-1:], 3 * frames, axis=0)  # then holds still for a long time ...
        flicker = (rng.random(hold.shape) < 0.5) * tick * rng.choice([-1.0, 1.0], hold.shape)
        longer = np.concatenate([action, hold + flicker])  # ... with the reading flickering by one step
        dataset = replace_episode(dataset, position, action=longer, **{"observation.state": longer.copy()})
    assert _findings(dataset) == []
