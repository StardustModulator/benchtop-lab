# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D2 · FPS and timestamps: a clean dataset passes; each timing fault is caught, and only it."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_data import DoctorDataset, Finding, Severity, run_checks
from benchtop_data.synthetic import replace_episode, synthetic_dataset

type FindingsOf = Callable[[DoctorDataset, str], list[Finding]]


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


@pytest.fixture
def findings_of() -> FindingsOf:
    """Run one check and return its findings (the report is validated on the way)."""
    return lambda dataset, check_id: list(run_checks(dataset, only=[check_id]).findings)


def _times(dataset: DoctorDataset, episode: int) -> npt.NDArray[np.float64]:
    timestamp = dataset.episodes[episode].timestamp
    assert timestamp is not None
    return timestamp.copy()


def _titles(findings: list[Finding]) -> list[str]:
    return [f.title for f in findings]


def test_clean_dataset_passes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    assert findings_of(clean, "D2") == []


def test_float32_timestamps_of_a_long_episode_pass(findings_of: FindingsOf) -> None:
    dataset = synthetic_dataset(1, seed=1)
    frames = 30 * 60 * 20  # 20 minutes at 30 fps, stored as float32 like LeRobot does
    stamps = (np.arange(frames, dtype=np.float32) / np.float32(30)).astype(np.float64)
    long = replace(dataset.episodes[0], timestamp=stamps, frame_index=np.arange(frames), values={})
    assert findings_of(replace(dataset, episodes=(long,)), "D2") == []


def test_fps_mismatch_is_one_error(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(replace(clean, fps=15.0), "D2")
    assert _titles(findings) == [
        "Metadata says 15\u00a0fps, timestamps advance at 30\u00a0fps",
        "Recorded at 15\u00a0fps",
    ]
    assert findings[0].severity is Severity.ERROR
    assert findings[1].severity is Severity.INFO


def test_other_fps_is_only_info_for_an_so101(findings_of: FindingsOf) -> None:
    dataset = synthetic_dataset(6, seed=2, fps=50.0)
    assert [(f.severity, f.title) for f in findings_of(dataset, "D2")] == [
        (Severity.INFO, "Recorded at 50\u00a0fps")
    ]
    assert findings_of(replace(dataset, robot_type="aloha"), "D2") == []


@pytest.mark.parametrize("fps", [0.0, -30.0])
def test_non_positive_fps(clean: DoctorDataset, findings_of: FindingsOf, fps: float) -> None:
    findings = findings_of(replace(clean, fps=fps), "D2")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR
    assert "frame rate is" in findings[0].title


def test_duplicate_timestamps(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    stamps = _times(clean, 3)
    stamps[11] = stamps[10]
    stamps[12:] -= 1 / 30  # a frame captured twice, the rest on time
    findings = findings_of(replace_episode(clean, 3, timestamp=stamps), "D2")
    assert _titles(findings) == ["Duplicate timestamps"]
    assert findings[0].episodes == (3,)


def test_backwards_timestamps(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    stamps = _times(clean, 1)
    stamps[20], stamps[21] = stamps[21], stamps[20]
    findings = findings_of(replace_episode(clean, 1, timestamp=stamps), "D2")
    assert "Timestamps go backwards" in _titles(findings)
    assert all(f.severity is Severity.ERROR for f in findings if f.title == "Timestamps go backwards")


def test_gaps_are_warnings_with_the_largest_gap(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    dataset = clean
    for episode in (2, 9):
        stamps = _times(dataset, episode)
        stamps[40:] += 5 / 30  # five frames dropped
        dataset = replace_episode(dataset, episode, timestamp=stamps)
    findings = findings_of(dataset, "D2")
    assert _titles(findings) == ["Gaps between frames (dropped frames)"]
    assert findings[0].severity is Severity.WARNING
    assert findings[0].episodes == (2, 9)
    assert "2 steps" in findings[0].detail
    assert "200\u00a0ms" in findings[0].detail


def test_jitter(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    stamps = _times(clean, 6)
    rng = np.random.default_rng(0)
    stamps[1:-1] += rng.uniform(-0.2, 0.2, len(stamps) - 2) / 30  # ±20% of a frame period
    findings = findings_of(replace_episode(clean, 6, timestamp=stamps), "D2")
    assert _titles(findings) == ["Uneven frame timing (jitter)"]
    assert findings[0].episodes == (6,)


def test_small_jitter_is_accepted(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    stamps = _times(clean, 6)
    stamps[1:-1] += np.random.default_rng(0).uniform(-0.05, 0.05, len(stamps) - 2) / 30
    assert findings_of(replace_episode(clean, 6, timestamp=stamps), "D2") == []


def test_episode_not_starting_at_zero(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(replace_episode(clean, 0, timestamp=_times(clean, 0) + 12.5), "D2")
    assert _titles(findings) == ["Episodes do not start at timestamp 0"]
    assert findings[0].episodes == (0,)


def test_frame_index_must_count_from_zero(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    frames = clean.episodes[8].length
    findings = findings_of(replace_episode(clean, 8, frame_index=np.arange(1, frames + 1)), "D2")
    assert _titles(findings) == ["frame_index does not count 0, 1, 2, … within each episode"]
    assert findings[0].severity is Severity.ERROR


def test_skipped_without_timestamps(clean: DoctorDataset) -> None:
    episodes = tuple(replace(e, timestamp=None) for e in clean.episodes)
    report = run_checks(replace(clean, episodes=episodes), only=["D2"])
    assert report.checks[0].status == "skipped"
    assert "timestamp" in (report.checks[0].skipped_reason or "")


@pytest.mark.parametrize(
    ("scale", "unit", "factor"),
    [
        (1e3, "milliseconds", "1,000"),
        (1e6, "microseconds", "1,000,000"),
        (1e9, "nanoseconds", "1,000,000,000"),
    ],
)
def test_timestamps_in_another_unit_are_named(
    clean: DoctorDataset, findings_of: FindingsOf, scale: float, unit: str, factor: str
) -> None:
    episodes = tuple(
        replace(e, timestamp=None if e.timestamp is None else e.timestamp * scale) for e in clean.episodes
    )
    findings = findings_of(replace(clean, episodes=episodes), "D2")
    assert findings[0].severity is Severity.ERROR
    assert f"the timestamps look like {unit}: divide them by {factor} to get seconds" in findings[0].fix
    # Regression: the title rounded the measured rate to one decimal, "timestamps advance at 0 fps".
    assert "advance at 0\u00a0fps" not in findings[0].title
    rate = {"milliseconds": "0.03", "microseconds": "0.00003", "nanoseconds": "0.00000003"}[unit]
    assert f"advance at {rate}\u00a0fps" in findings[0].title


def test_an_infinite_timestamp_is_left_to_d1(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    stamps = _times(clean, 2)
    stamps[30] = np.inf
    assert all("inf" not in f.detail for f in findings_of(replace_episode(clean, 2, timestamp=stamps), "D2"))
