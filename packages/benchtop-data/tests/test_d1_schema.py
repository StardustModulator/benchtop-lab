# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D1 · Schema and features: a clean dataset passes; each broken schema is caught, and only it."""

from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_data import REGISTRY, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.so101 import JOINT_NAMES
from benchtop_data.synthetic import replace_episode, synthetic_dataset

type FindingsOf = Callable[[DoctorDataset, str], list[Finding]]


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


@pytest.fixture
def findings_of() -> FindingsOf:
    """Run one check and return its findings (the report is validated on the way)."""
    return lambda dataset, check_id: list(run_checks(dataset, only=[check_id]).findings)


def _features(dataset: DoctorDataset, **changes: FeatureSpec | None) -> DoctorDataset:
    features = dict(dataset.features)
    for name, spec in changes.items():
        key = name.replace("__", ".")
        if spec is None:
            features.pop(key, None)
        else:
            features[key] = spec
    return replace(dataset, features=MappingProxyType(features))


def _titles(findings: list[Finding]) -> list[str]:
    return [f.title for f in findings]


def test_clean_dataset_passes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    assert findings_of(clean, "D1") == []


def test_missing_action_is_an_error(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(_features(clean, action=None), "D1")
    assert _titles(findings) == ["Missing feature action"]
    assert findings[0].severity is Severity.ERROR
    assert findings[0].episodes == ()
    assert "observation.state" in findings[0].detail


def test_missing_state_skips_the_checks_that_need_it(clean: DoctorDataset) -> None:
    report = run_checks(_features(clean, observation__state=None))
    assert _titles(list(report.findings_for("D1"))) == ["Missing feature observation.state"]
    statuses = {c.check_id: c.status for c in report.checks}
    assert statuses["D5"] == "skipped"
    assert statuses["D4"] == "passed"  # the action alone still shows motion
    assert report.score == 50  # an error caps the score


def test_non_float_or_non_flat_features(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    broken = _features(
        clean,
        action=FeatureSpec("int64", (6,), JOINT_NAMES),
        observation__environment_state=FeatureSpec("float32", (2, 3), None),
    )
    titles = _titles(findings_of(broken, "D1"))
    assert "action is not a flat vector of floats" in titles
    assert "observation.environment_state is not a flat vector of floats" in titles


def test_wrong_joint_order_is_an_error(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    shuffled = (JOINT_NAMES[1], JOINT_NAMES[0], *JOINT_NAMES[2:])
    findings = findings_of(_features(clean, action=FeatureSpec("float32", (6,), shuffled)), "D1")
    assert _titles(findings) == ["action does not have the SO-101 joint names (same names, different order)"]
    assert findings[0].severity is Severity.ERROR


def test_wrong_joint_names_are_an_error(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    names = tuple(f"joint_{i}" for i in range(7))
    findings = findings_of(_features(clean, observation__state=FeatureSpec("float32", (7,), names)), "D1")
    assert _titles(findings) == ["observation.state does not have the SO-101 joint names"]


def test_missing_names_are_a_warning(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(_features(clean, action=FeatureSpec("float32", (6,), None)), "D1")
    assert _titles(findings) == ["action has no joint names"]
    assert findings[0].severity is Severity.WARNING


def test_robot_type(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    missing = findings_of(replace(clean, robot_type=None), "D1")
    assert _titles(missing) == ["No robot_type in meta/info.json"]
    assert missing[0].severity is Severity.WARNING
    other = findings_of(replace(clean, robot_type="koch_follower"), "D1")
    assert [(f.severity, f.title) for f in other] == [
        (Severity.INFO, "Robot type 'koch_follower' is not an SO-101")
    ]
    # other robots may use any names
    assert (
        findings_of(
            _features(
                replace(clean, robot_type="koch_follower"),
                action=FeatureSpec("float32", (3,), ("a", "b", "c")),
            ),
            "D1",
        )[0].severity
        is Severity.INFO
    )
    assert findings_of(replace(clean, robot_type="SO101_Follower"), "D1") == []


def test_old_format_is_an_error(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    assert _titles(findings_of(replace(clean, codebase_version="v2.1"), "D1")) == [
        "Unsupported dataset format v2.1"
    ]


def test_missing_bookkeeping_columns(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(_features(clean, timestamp=None, frame_index=None), "D1")
    assert _titles(findings) == ["Missing bookkeeping columns timestamp, frame_index"]


def test_metadata_counts_must_match_the_data(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(replace(clean, declared_episodes=21), "D1")
    assert _titles(findings) == ["meta/info.json does not match the data files"]
    assert "21 episodes" in findings[0].detail
    assert "20 episodes" in findings[0].detail


def test_episode_lengths_must_match_meta_episodes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    episodes = list(clean.episodes)
    episodes[2] = replace(episodes[2], declared_length=episodes[2].length + 1)
    episodes[5] = replace(episodes[5], declared_length=None)
    findings = findings_of(replace(clean, episodes=tuple(episodes)), "D1")
    assert _titles(findings) == [
        "Episode lengths in meta/episodes do not match the data",
        "Episodes missing from meta/episodes",
    ]
    assert [f.episodes for f in findings] == [(2,), (5,)]


def test_episodes_listed_more_than_once_in_meta_episodes(
    clean: DoctorDataset, findings_of: FindingsOf
) -> None:
    assert clean.duplicate_listings == ()
    assert "Episodes listed more than once in meta/episodes" not in _titles(findings_of(clean, "D1"))
    findings = findings_of(replace(clean, duplicate_listings=(3, 7)), "D1")
    assert _titles(findings) == ["Episodes listed more than once in meta/episodes"]
    assert findings[0].episodes == (3, 7)
    assert findings[0].severity is Severity.ERROR
    assert "episodes 3 and 7" in findings[0].detail


def test_empty_dataset(clean: DoctorDataset) -> None:
    empty = replace(clean, episodes=(), declared_episodes=0, declared_frames=0)
    report = run_checks(empty)
    assert _titles(list(report.findings)) == ["The dataset has no episodes"]
    skipped = {c.check_id for c in report.checks if c.status == "skipped"}
    assert skipped == {check.id for check in REGISTRY} - {"D1"}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_errors(clean: DoctorDataset, findings_of: FindingsOf, bad: float) -> None:
    action = clean.episodes[4].values["action"].copy()
    action[10, 2] = bad
    findings = findings_of(replace_episode(clean, 4, action=action), "D1")
    assert _titles(findings) == ["action contains NaN or infinite values"]
    assert findings[0].episodes == (4,)


def test_non_finite_timestamps_are_errors(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    """Review S31: a NaN timestamp made every D2 comparison false and the dataset scored 100."""
    stamps = clean.episodes[2].timestamp
    assert stamps is not None
    broken = stamps.copy()
    broken[7] = np.nan
    findings = findings_of(replace_episode(clean, 2, timestamp=broken), "D1")
    assert _titles(findings) == ["timestamp contains NaN or infinite values"]
    assert findings[0].episodes == (2,)
