# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D4 · Idle frames: still stretches at the start or end are caught; noise and short pauses are not."""

from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_data import DoctorConfig, DoctorDataset, EpisodeData, Finding, Severity, run_checks
from benchtop_data.checks.idle import idle_run
from benchtop_data.synthetic import synthetic_dataset

type FindingsOf = Callable[[DoctorDataset, str], list[Finding]]


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


@pytest.fixture
def findings_of() -> FindingsOf:
    """Run one check and return its findings (the report is validated on the way)."""
    return lambda dataset, check_id: list(run_checks(dataset, only=[check_id]).findings)


def _padded(episode: EpisodeData, *, start: int = 0, end: int = 0, noise: float = 0.0) -> EpisodeData:
    """Hold the first frame for `start` extra frames and the last for `end`, with optional sensor noise."""
    rng = np.random.default_rng(episode.index)
    values = {}
    for name, array in episode.values.items():
        padded = np.concatenate([array[:1].repeat(start, axis=0), array, array[-1:].repeat(end, axis=0)])
        values[name] = padded + rng.normal(0, noise, padded.shape)
    frames = episode.length + start + end
    return replace(
        episode,
        declared_length=frames,
        timestamp=np.arange(frames) / 30.0,
        frame_index=np.arange(frames),
        values=MappingProxyType(values),
    )


def _with(dataset: DoctorDataset, changes: dict[int, EpisodeData]) -> DoctorDataset:
    episodes = tuple(changes.get(e.index, e) for e in dataset.episodes)
    return replace(dataset, episodes=episodes, declared_frames=sum(e.length for e in episodes))


def test_clean_dataset_passes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    assert findings_of(clean, "D4") == []


def test_idle_start_and_end(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    dataset = _with(clean, {2: _padded(clean.episodes[2], start=90), 7: _padded(clean.episodes[7], end=60)})
    findings = findings_of(dataset, "D4")
    assert [(f.title, f.episodes) for f in findings] == [
        ("Idle frames at the start of episodes", (2,)),
        ("Idle frames at the end of episodes", (7,)),
    ]
    assert all(f.severity is Severity.WARNING for f in findings)
    assert "longest 3" in findings[0].detail  # 90 frames held + the slow start of the reach, at 30 fps


def test_sensor_noise_while_still_counts_as_idle(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    dataset = _with(clean, {4: _padded(clean.episodes[4], start=60, noise=0.2)})
    assert [f.episodes for f in findings_of(dataset, "D4")] == [(4,)]


def test_a_short_pause_is_fine(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    dataset = _with(clean, {4: _padded(clean.episodes[4], start=10, end=10)})
    assert findings_of(dataset, "D4") == []


def test_threshold_is_configurable(clean: DoctorDataset) -> None:
    dataset = _with(clean, {4: _padded(clean.episodes[4], start=90)})
    relaxed = DoctorConfig.model_validate({"idle": {"max_idle_s": 10}})
    assert run_checks(dataset, only=["D4"], config=relaxed).findings == ()


def test_an_arm_that_never_moves(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    episode = clean.episodes[9]
    frozen = {name: array[:1].repeat(episode.length, axis=0) for name, array in episode.values.items()}
    dataset = _with(clean, {9: replace(episode, values=MappingProxyType(frozen))})
    findings = findings_of(dataset, "D4")
    assert [(f.title, f.episodes) for f in findings] == [("Episodes where the arm never moves", (9,))]


def test_other_robots_use_a_relative_tolerance(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    # radians-scale data from another robot: 1 unit of tolerance would hide everything
    scaled = tuple(
        replace(e, values=MappingProxyType({k: v / 57.3 for k, v in e.values.items()}))
        for e in clean.episodes
    )
    other = replace(clean, robot_type="koch_follower", episodes=scaled)
    assert findings_of(other, "D4") == []
    idle = _with(other, {2: _padded(other.episodes[2], start=90)})
    assert [f.episodes for f in findings_of(idle, "D4")] == [(2,)]


def test_idle_run() -> None:
    values = np.array([[0.0, 0.0], [0.5, -0.5], [0.9, 0.0], [1.5, 0.0], [0.0, 0.0]])
    assert idle_run(values, np.array([1.0, 1.0])) == 3
    assert idle_run(values, np.array([2.0, 2.0])) == 5
    assert idle_run(values[:0], np.array([1.0, 1.0])) == 0


@pytest.mark.parametrize("missing", ["fps", "features"])
def test_skipped_when_it_cannot_run(clean: DoctorDataset, missing: str) -> None:
    broken = replace(clean, fps=0.0) if missing == "fps" else replace(clean, features=MappingProxyType({}))
    report = run_checks(broken, only=["D4"])
    assert report.checks[0].status == "skipped"


def test_single_frame_episodes_are_left_to_d3(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    episode = clean.episodes[3]
    one = replace(
        episode,
        declared_length=1,
        timestamp=np.zeros(1),
        frame_index=np.zeros(1, np.int64),
        values=MappingProxyType({k: v[:1] for k, v in episode.values.items()}),
    )
    assert findings_of(_with(clean, {3: one}), "D4") == []
