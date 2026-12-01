# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D8 · Gripper chatter: rapid open/close bursts are caught; a pick, a regrasp, slow cycling and a stalled
grip's wobble are not."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_data import DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks.chatter import densest_swings, turning_points
from benchtop_data.synthetic import replace_episode, synthetic_dataset

type FloatArray = npt.NDArray[np.float64]

GRIPPER = 5


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(10, seed=8)


def _findings(dataset: DoctorDataset) -> list[Finding]:
    return list(run_checks(dataset, only=["D8"]).findings)


def _square(frames: int, period: int, low: float, high: float) -> FloatArray:
    """A gripper toggling between `low` and `high` every `period` frames."""
    return np.where((np.arange(frames) // period) % 2 == 0, high, low).astype(np.float64)


def _with_gripper(
    dataset: DoctorDataset, position: int, feature: str, start: int, values: FloatArray
) -> DoctorDataset:
    """Replace the gripper from frame `start` with `values`, holding the last value to the end."""
    array = dataset.episodes[position].values[feature].copy()
    array[start : start + len(values), GRIPPER] = values
    array[start + len(values) :, GRIPPER] = values[-1]
    return replace_episode(dataset, position, **{feature: array})


def test_clean_dataset_passes(clean: DoctorDataset) -> None:
    assert _findings(clean) == []


def test_a_chattering_command_is_found(clean: DoctorDataset) -> None:
    dataset = _with_gripper(clean, 6, "action", 20, _square(40, 4, 0.0, 60.0))  # 10 toggles in 1.3 s
    findings = _findings(dataset)
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "Gripper chatter in the action", (6,))
    ]
    assert (
        "swings (opens or closes) at least 4 times within 2\u00a0s (by 20 points or more each time) "
        "in episode 6" in findings[0].detail
    )
    assert "The worst is episode 6:" in findings[0].detail
    assert "lerobot-edit-dataset" in findings[0].fix


def test_the_state_following_a_chattering_command_is_not_reported_twice(clean: DoctorDataset) -> None:
    chatter = _square(40, 4, 25.0, 60.0)
    dataset = _with_gripper(clean, 6, "action", 20, chatter)
    dataset = _with_gripper(dataset, 6, "observation.state", 22, chatter)
    assert [f.title for f in _findings(dataset)] == ["Gripper chatter in the action"]


def test_a_chattering_measurement_alone_is_found(clean: DoctorDataset) -> None:
    dataset = _with_gripper(clean, 2, "observation.state", 30, _square(30, 3, 25.0, 55.0))
    findings = _findings(dataset)
    assert [(f.title, f.episodes) for f in findings] == [("Gripper chatter in the state", (2,))]
    assert "although its command is calm" in findings[0].detail


@pytest.mark.parametrize(
    ("values", "why"),
    [
        (
            np.concatenate([np.full(10, 60.0), np.full(15, 0.0), np.full(15, 60.0), np.full(15, 0.0)]),
            "regrasp",
        ),
        (_square(120, 25, 0.0, 60.0), "slow cycling: four swings in 3.3 s"),
        (_square(40, 2, 20.0, 35.0), "fast wobble smaller than a swing"),
    ],
)
def test_normal_gripper_use_is_not_chatter(clean: DoctorDataset, values: FloatArray, why: str) -> None:
    assert _findings(_with_gripper(clean, 4, "action", 0, values)) == [], why


def test_the_limits_are_configurable(clean: DoctorDataset) -> None:
    from benchtop_data import DoctorConfig

    dataset = _with_gripper(clean, 4, "action", 0, _square(120, 25, 0.0, 60.0))
    config = DoctorConfig.model_validate({"chatter": {"window_s": 4.0}})
    report = run_checks(dataset, only=["D8"], config=config)
    assert [f.episodes for f in report.findings] == [(4,)]


def test_other_robots_use_the_grippers_range(clean: DoctorDataset) -> None:
    """A 0–1 gripper on another robot: swings are a fraction of its range."""
    features = dict(clean.features)
    names = ("j1", "j2", "j3", "j4", "j5", "Gripper_Open")
    for name in ("action", "observation.state"):
        features[name] = FeatureSpec(dtype="float32", shape=(6,), names=names)
    episodes = []
    for episode in clean.episodes:
        values = dict(episode.values)
        for name in ("action", "observation.state"):
            scaled = values[name].copy()
            scaled[:, GRIPPER] /= 100.0
            values[name] = scaled
        episodes.append(replace(episode, values=MappingProxyType(values)))
    other = replace(clean, robot_type="aloha", features=MappingProxyType(features), episodes=tuple(episodes))
    assert _findings(other) == []
    findings = _findings(_with_gripper(other, 1, "action", 10, _square(30, 3, 0.0, 0.6)))
    assert [(f.title, f.episodes) for f in findings] == [("Gripper chatter in the action", (1,))]
    assert "20% of its range" in findings[0].detail


def test_skipped_without_a_gripper(clean: DoctorDataset) -> None:
    features = dict(clean.features)
    for name in ("action", "observation.state"):
        features[name] = FeatureSpec(dtype="float32", shape=(6,), names=tuple(f"j{i}" for i in range(6)))
    report = run_checks(replace(clean, robot_type="other", features=MappingProxyType(features)), only=["D8"])
    assert report.checks[0].status == "skipped"
    assert "no gripper component" in (report.checks[0].skipped_reason or "")


def test_skipped_without_a_frame_rate(clean: DoctorDataset) -> None:
    report = run_checks(replace(clean, fps=0.0), only=["D8"])
    assert report.checks[0].status == "skipped"


def test_turning_points() -> None:
    signal = np.array([0.0, 5, 30, 28, 2, 1, 40, 41, 39, np.nan, 10])
    assert turning_points(signal, 20.0) == [0, 2, 5, 7, 10]
    assert turning_points(np.array([0.0, 5, 10, 5, 0]), 20.0) == []
    assert turning_points(np.array([50.0, 10, 12]), 20.0) == [0, 1]
    assert turning_points(np.array([np.nan, 1.0]), 1.0) == []


def test_densest_swings() -> None:
    assert densest_swings([], 10) == (0, 0, 0)
    assert densest_swings([0, 30], 10) == (0, 0, 0)
    assert densest_swings([0, 30, 33, 36, 39, 80], 10) == (3, 30, 39)
    assert densest_swings([0, 5, 10, 15], 15) == (3, 0, 15)
