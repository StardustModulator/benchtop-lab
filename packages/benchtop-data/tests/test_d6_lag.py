# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D6 · Action–state lag: shifted, leading and unrelated columns are caught; a controller's delay is not."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_data import DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks.lag import estimate_lag
from benchtop_data.synthetic import replace_episode, synthetic_dataset

type FloatArray = npt.NDArray[np.float64]


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(12, seed=3)


def _findings(dataset: DoctorDataset) -> list[Finding]:
    return list(run_checks(dataset, only=["D6"]).findings)


def _delay(values: FloatArray, frames: int) -> FloatArray:
    """Shift a column later by `frames` (positive) or earlier (negative), holding the end values."""
    if frames > 0:
        return np.concatenate([values[:1].repeat(frames, axis=0), values[:-frames]])
    return np.concatenate([values[-frames:], values[-1:].repeat(-frames, axis=0)])


def _shift_action(dataset: DoctorDataset, position: int, frames: int) -> DoctorDataset:
    action = dataset.episodes[position].values["action"]
    return replace_episode(dataset, position, action=_delay(action, frames))


def test_clean_dataset_passes(clean: DoctorDataset) -> None:
    assert _findings(clean) == []
    report = run_checks(clean, only=["D6"])
    assert report.checks[0].status == "passed"


@pytest.mark.parametrize("rows", [0, 1])
def test_an_empty_or_one_frame_episode_is_skipped_not_a_crash(clean: DoctorDataset, rows: int) -> None:
    # Regression: np.ptp on a zero-row action raised ValueError and aborted the whole diagnosis.
    empty: FloatArray = np.zeros((rows, 6))
    episode = replace(
        clean.episodes[0],
        values=MappingProxyType({**clean.episodes[0].values, "action": empty, "observation.state": empty}),
    )
    dataset = replace(clean, episodes=(episode, *clean.episodes[1:]))
    assert all(finding.check_id == "D6" for finding in _findings(dataset))


def test_the_synthetic_controller_delay_is_measured() -> None:
    episode = synthetic_dataset(1, seed=4).episodes[0]
    estimate = estimate_lag(
        episode.values["action"][:, :5], episode.values["observation.state"][:, :5], search=15
    )
    assert estimate is not None
    assert estimate.frames == 2
    assert estimate.refined == pytest.approx(2.0, abs=0.2)
    assert estimate.correlation > 0.9
    assert not estimate.at_edge


def test_an_action_recorded_too_early_trails_by_too_many_frames(clean: DoctorDataset) -> None:
    findings = _findings(_shift_action(clean, 4, -6))  # state now trails by 2 + 6 = 8 frames
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "The state trails the action by more than 5 frames", (4,))
    ]
    assert "8 frames (267\u00a0ms) late (median; the longest is 8 frames)" in findings[0].detail


@pytest.mark.parametrize(("shift", "flagged"), [(-3, False), (-4, True)])
def test_the_lag_limit_is_inclusive(clean: DoctorDataset, shift: int, flagged: bool) -> None:
    findings = _findings(_shift_action(clean, 1, shift))  # 2 + 3 = 5 frames is allowed, 6 is not
    assert bool(findings) is flagged


def test_a_state_that_moves_before_the_action_is_misaligned(clean: DoctorDataset) -> None:
    findings = _findings(_shift_action(clean, 2, 5))  # the action now comes 3 frames after the state
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "The state moves before the action", (2,))
    ]
    assert "about 3 frames" in findings[0].fix
    assert "3 frames before" in findings[0].detail


def test_a_frozen_state_does_not_follow_the_action(clean: DoctorDataset) -> None:
    episode = clean.episodes[5]
    state = episode.values["observation.state"]
    frozen = state[:1] + np.random.default_rng(0).normal(0, 0.05, state.shape)
    findings = _findings(replace_episode(clean, 5, **{"observation.state": frozen}))
    assert [(f.title, f.episodes) for f in findings] == [("The state does not follow the action", (5,))]
    assert "lerobot-edit-dataset" in findings[0].fix


def test_every_episode_misaligned_costs_the_whole_share(clean: DoctorDataset) -> None:
    shifted = clean
    for position in range(len(clean.episodes)):
        shifted = _shift_action(shifted, position, -8)
    report = run_checks(shifted, only=["D6"])
    assert report.findings[0].episodes == tuple(range(len(clean.episodes)))
    assert report.checks[0].penalty == 1.0


def test_episodes_that_do_not_move_are_left_to_d4(clean: DoctorDataset) -> None:
    episode = clean.episodes[0]
    still = np.repeat(episode.values["action"][:1], episode.length, axis=0)
    dataset = replace_episode(clean, 0, action=still, **{"observation.state": still.copy()})
    assert _findings(dataset) == []


def test_episodes_with_nan_are_left_to_d1(clean: DoctorDataset) -> None:
    action = clean.episodes[0].values["action"].copy()
    action[10, 2] = np.nan
    assert _findings(replace_episode(_shift_action(clean, 0, -8), 0, action=action)) == []


def test_other_robots_use_relative_units(clean: DoctorDataset) -> None:
    """Unknown units: values scaled to a 0–1 range still show the same delays."""
    scaled = replace(clean, robot_type="koch_follower")
    episodes = tuple(
        replace(e, values=MappingProxyType({name: array / 200.0 for name, array in e.values.items()}))
        for e in scaled.episodes
    )
    scaled = replace(scaled, episodes=episodes)
    assert _findings(scaled) == []
    findings = _findings(_shift_action(scaled, 3, -6))
    assert [(f.title, f.episodes) for f in findings] == [
        ("The state trails the action by more than 5 frames", (3,))
    ]


def test_skipped_without_matching_state_and_action(clean: DoctorDataset) -> None:
    features = dict(clean.features)
    features["observation.state"] = FeatureSpec(dtype="float32", shape=(5,), names=None)
    report = run_checks(replace(clean, features=MappingProxyType(features)), only=["D6"])
    assert report.checks[0].status == "skipped"
    assert "same components" in (report.checks[0].skipped_reason or "")
    no_state = dict(clean.features)
    del no_state["observation.state"]
    report = run_checks(replace(clean, features=MappingProxyType(no_state)), only=["D6"])
    assert report.checks[0].skipped_reason == "the dataset has no observation.state (see D1)"


def test_estimate_lag_on_a_known_signal() -> None:
    t = np.arange(200)
    action = np.stack([np.sin(t / 9.0), np.cos(t / 13.0)], axis=1)
    state = _delay(action, 4)
    estimate = estimate_lag(action, state, search=10)
    assert estimate is not None
    assert (estimate.frames, estimate.at_edge) == (4, False)
    beyond = estimate_lag(action, _delay(action, 12), search=10)
    assert beyond is not None
    assert (beyond.frames, beyond.at_edge) == (10, True)


@pytest.mark.parametrize(
    "action",
    [
        np.zeros((5, 2)),  # too short
        np.zeros((40, 2)),  # never moves
        np.full((40, 2), np.nan),  # not finite
    ],
)
def test_estimate_lag_declines_what_it_cannot_measure(action: FloatArray) -> None:
    assert estimate_lag(action, action.copy(), search=10) is None
    assert estimate_lag(np.zeros((40, 2)), np.zeros((40, 3)), search=5) is None


def test_an_exactly_frozen_state_does_not_follow_the_action(clean: DoctorDataset) -> None:
    """Review S32: a bit-exact constant state (a disconnected follower) used to be dropped silently."""
    state = clean.episodes[5].values["observation.state"]
    frozen = np.repeat(state[:1], len(state), axis=0)
    findings = _findings(replace_episode(clean, 5, **{"observation.state": frozen}))
    assert [(f.title, f.episodes) for f in findings] == [("The state does not follow the action", (5,))]


def _noisy_state(dataset: DoctorDataset, sigma: float, lead: int) -> DoctorDataset:
    """State = action + white noise, moving `lead` frames before the action (0: no delay at all)."""
    rng = np.random.default_rng(1)
    for position, episode in enumerate(dataset.episodes):
        action = episode.values["action"]
        state = action + rng.normal(0, sigma, action.shape)
        if lead:
            state = _delay(state, -lead)
        dataset = replace_episode(dataset, position, **{"observation.state": state})
    return dataset


@pytest.mark.parametrize("sigma", [0.05, 0.3, 0.6])
def test_a_zero_delay_with_noisy_readings_is_not_a_lead(clean: DoctorDataset, sigma: float) -> None:
    """Review S32: noise made a zero delay peak at −1 frame by chance, reported as a lead."""
    assert _findings(_noisy_state(clean, sigma, 0)) == []


def test_a_one_frame_lead_is_caught_through_noise(clean: DoctorDataset) -> None:
    findings = _findings(_noisy_state(clean, 0.3, 1))
    assert [(f.title, f.episodes) for f in findings] == [
        ("The state moves before the action", tuple(range(len(clean.episodes))))
    ]
    assert "about 1 frame:" in findings[0].fix
