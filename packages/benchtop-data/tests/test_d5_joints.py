# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D5 · Joint limits and units: ranges, radians, 0-1 grippers and flipped joints or grippers."""

from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_data import DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks.joints import grasp_gaps
from benchtop_data.synthetic import replace_episode, synthetic_dataset

type FindingsOf = Callable[[DoctorDataset, str], list[Finding]]


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


@pytest.fixture
def findings_of() -> FindingsOf:
    """Run one check and return its findings (the report is validated on the way)."""
    return lambda dataset, check_id: list(run_checks(dataset, only=[check_id]).findings)


type Transform = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]

STATE, ACTION = "observation.state", "action"


def _mapped(
    dataset: DoctorDataset, transform: Transform, names: tuple[str, ...] = (STATE, ACTION)
) -> DoctorDataset:
    episodes = tuple(
        replace(
            e,
            values=MappingProxyType(
                {k: transform(v.copy()) if k in names else v for k, v in e.values.items()}
            ),
        )
        for e in dataset.episodes
    )
    return replace(dataset, episodes=episodes)


def _titles(findings: list[Finding]) -> list[str]:
    return [f.title for f in findings]


def test_clean_dataset_passes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    assert findings_of(clean, "D5") == []


def test_out_of_range_state_names_joint_and_episode(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    state = clean.episodes[6].values[STATE].copy()
    state[30:40, 0] = 131.0  # shoulder_pan past its +110° stop
    findings = findings_of(replace_episode(clean, 6, **{STATE: state}), "D5")
    assert _titles(findings) == ["observation.state: values outside the SO-101's range"]
    assert findings[0].severity is Severity.ERROR
    assert findings[0].episodes == (6,)
    assert "shoulder_pan.pos reaches" in findings[0].detail
    assert "131" in findings[0].detail


def test_values_within_the_margin_pass(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    action = clean.episodes[1].values[ACTION].copy()
    action[5, 0] = 113.0  # 3° past the stop, within the 5° margin
    action[6, 5] = -2.0  # gripper squeezed slightly past 0
    action[7, 4] = 178.0  # wrist roll near a full turn, as a real arm reports it
    assert findings_of(replace_episode(clean, 1, action=action), "D5") == []


def test_gripper_out_of_range(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    action = clean.episodes[2].values[ACTION].copy()
    action[:, 5] += 50.0  # opens to 110%, past the 5-point margin
    findings = findings_of(replace_episode(clean, 2, action=action), "D5")
    assert _titles(findings) == ["action: values outside the SO-101's range"]
    assert "gripper.pos" in findings[0].detail


def test_radians_recorded_as_degrees(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    def to_radians(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, :5] = np.radians(values[:, :5])
        return values

    findings = findings_of(_mapped(clean, to_radians), "D5")
    assert _titles(findings) == [
        "observation.state: arm joints look like radians, not degrees",
        "action: arm joints look like radians, not degrees",
    ]
    assert all(f.severity is Severity.ERROR for f in findings)


def test_an_arm_resting_at_zero_is_not_radians(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    def still(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, :5] = 0.0
        return values

    assert findings_of(_mapped(clean, still), "D5") == []


def test_gripper_as_a_fraction(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    def fraction(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = np.clip(values[:, 5], 0, 100) / 100
        return values

    findings = findings_of(_mapped(clean, fraction, (ACTION,)), "D5")
    assert _titles(findings) == ["action: the gripper looks like a 0 to 1 fraction, not 0 to 100"]


def test_inverted_joint(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    def invert_pan(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 0] = -values[:, 0]
        return values

    findings = findings_of(_mapped(clean, invert_pan, (ACTION,)), "D5")
    assert _titles(findings) == ["Action and state move in opposite directions for 1 joint"]
    assert "shoulder_pan.pos (correlation" in findings[0].detail


def test_flipped_gripper_is_a_warning(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    def flip(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = 100.0 - values[:, 5]
        return values

    findings = findings_of(_mapped(clean, flip), "D5")
    assert _titles(findings) == ["The gripper may be recorded the wrong way round (0 should be closed)"]
    assert findings[0].severity is Severity.WARNING
    assert "20 of 20 stretches" in findings[0].detail


def test_gripper_flip_needs_several_grasps(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    def flip(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = 100.0 - values[:, 5]
        return values

    few = replace(clean, episodes=clean.episodes[:2], declared_episodes=2)
    assert findings_of(_mapped(few, flip), "D5") == []


def test_grasp_gaps() -> None:
    action = np.array([60.0] * 5 + [0.0] * 10)
    state = np.array([60.0] * 5 + [25.0] * 10)
    assert grasp_gaps(state, action, min_gap=5, min_frames=5) == [25.0]
    assert grasp_gaps(100 - state, 100 - action, min_gap=5, min_frames=5) == [-25.0]
    assert grasp_gaps(state, action, min_gap=5, min_frames=20) == []
    assert grasp_gaps(state[:2], action[:2], min_gap=5, min_frames=1) == []


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"robot_type": "koch_follower"}, "is not an SO-101"),
        ({"robot_type": None}, "no robot_type"),
        ({"fps": 0.0}, "frame rate"),
        ({"episodes": ()}, "no episodes"),
    ],
)
def test_skipped_when_not_applicable(clean: DoctorDataset, changes: dict[str, object], reason: str) -> None:
    report = run_checks(replace(clean, **changes), only=["D5"])  # type: ignore[arg-type]
    assert report.checks[0].status == "skipped"
    assert reason in (report.checks[0].skipped_reason or "")


def test_skipped_without_so101_names(clean: DoctorDataset) -> None:
    features = dict(clean.features) | {ACTION: FeatureSpec("float32", (6,), None)}
    report = run_checks(replace(clean, features=MappingProxyType(features)), only=["D5"])
    assert "six SO-101 joint names" in (report.checks[0].skipped_reason or "")
    missing = {k: v for k, v in clean.features.items() if k != STATE}
    report = run_checks(replace(clean, features=MappingProxyType(missing)), only=["D5"])
    assert "no observation.state" in (report.checks[0].skipped_reason or "")


def test_a_gripper_that_stays_nearly_closed_is_not_a_fraction(
    clean: DoctorDataset, findings_of: FindingsOf
) -> None:
    """Review S31: a push task holds the gripper closed; readings of 0.2 to 0.9 are noise, not a fraction."""
    rng = np.random.default_rng(3)

    def closed(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = rng.uniform(0.2, 0.9, len(values))
        return values

    assert findings_of(_mapped(clean, closed), "D5") == []


def test_a_fraction_gripper_is_a_warning_and_the_arm_range_is_still_checked(
    clean: DoctorDataset, findings_of: FindingsOf
) -> None:
    def fraction_and_far(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = np.clip(values[:, 5], 0, 100) / 100
        values[:10, 0] = 150.0
        return values

    findings = findings_of(_mapped(clean, fraction_and_far, (ACTION,)), "D5")
    assert [(f.severity, f.title) for f in findings] == [
        (Severity.ERROR, "action: values outside the SO-101's range"),
        (Severity.WARNING, "action: the gripper looks like a 0 to 1 fraction, not 0 to 100"),
    ]


def test_a_closed_gripper_with_sparse_spikes_is_not_a_fraction(
    clean: DoctorDataset, findings_of: FindingsOf
) -> None:
    """Re-review S31: a steady 0.3 with a 0.9 spike every 20th frame has a median step of 0."""

    def spiky(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = 0.3
        values[::20, 5] = 0.9
        return values

    assert findings_of(_mapped(clean, spiky), "D5") == []


def test_a_gripper_flipped_in_every_episode_costs_the_whole_share(clean: DoctorDataset) -> None:
    """Re-review S31: data-derived warnings name their episodes, so a habit costs all of D5's share."""

    def flip(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        values[:, 5] = 100.0 - values[:, 5]
        return values

    report = run_checks(_mapped(clean, flip), only=["D5"])
    assert report.findings[0].episodes == tuple(range(20))
    assert report.checks[0].penalty == pytest.approx(1.0)
