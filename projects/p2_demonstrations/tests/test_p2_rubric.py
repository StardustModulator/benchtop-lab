# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's rubric.yaml is checks-only (ADR-052, ADR-055); its Pass bars are the calibrated thresholds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ArtifactCriterion, CheckCriterion, ReflectionCriterion, Rubric

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
THRESHOLDS = ROOT / "baselines" / "calibration" / "thresholds.json"
HAND_IN = PROJECT / "lesson" / "07-find-the-planted-problems.md"


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _criteria(rubric: Rubric, level: str) -> list[object]:
    return [criterion for lvl, criterion in rubric.grades.by_level() if lvl == level]


def _checks(rubric: Rubric, level: str) -> set[tuple[str, str, float]]:
    return {(c.check, c.op, c.value) for c in _criteria(rubric, level) if isinstance(c, CheckCriterion)}


def test_the_rubric_names_this_folder_and_grades_no_policy(rubric: Rubric) -> None:
    assert rubric.project == PROJECT.name == "p2_demonstrations"
    assert rubric.grades_policy is False
    assert rubric.suites == []
    assert rubric.policy_inputs == []


def test_pass_is_plan_5_3s_quality_gate_coverage_and_diagnosis(rubric: Rubric) -> None:
    assert _checks(rubric, "pass") == {
        ("dataset_episodes", ">=", 100),
        ("doctor_errors", "<=", 0),
        ("doctor_score", ">=", 90),
        ("workspace_coverage", ">=", 0.8),
        ("diagnosis_correct", ">=", 3),
        ("diagnosis_wrong", "<=", 0),
    }
    artifacts = {c.artifact for c in _criteria(rubric, "pass") if isinstance(c, ArtifactCriterion)}
    assert artifacts == {"expert_dataset", "expert_doctor_report", "diagnosis"}


def test_merit_adds_teleoperation_and_distinction_its_trimming_and_the_analysis(rubric: Rubric) -> None:
    merit = _criteria(rubric, "merit")
    assert {c.artifact for c in merit if isinstance(c, ArtifactCriterion)} == {"teleop_dataset"}
    assert _checks(rubric, "merit") == {("teleop_episodes", ">=", 10), ("teleop_errors", "<=", 0)}
    assert {(c.reflection, c.min_words) for c in merit if isinstance(c, ReflectionCriterion)} == {
        ("consistency", 100)
    }
    distinction = _criteria(rubric, "distinction")
    assert _checks(rubric, "distinction") == {("teleop_score", ">=", 90), ("teleop_idle_episodes", "<=", 0)}
    assert {(c.reflection, c.min_words) for c in distinction if isinstance(c, ReflectionCriterion)} == {
        ("costs", 150)
    }


def test_the_calibrated_thresholds_are_the_rubrics_bars(rubric: Rubric) -> None:
    """S38 calibrated P2's dataset bars (ADR-047); the rubric uses the same ids, levels, ops and values."""
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["projects"]["p2_demonstrations"]
    assert thresholds, "thresholds.json has no p2_demonstrations entries"
    for threshold in thresholds:
        assert threshold["status"] == "calibrated", threshold["id"]
        assert (threshold["id"], threshold["op"], threshold["value"]) in _checks(rubric, threshold["level"])


def test_every_check_is_graded_and_every_artifact_lives_in_outputs(rubric: Rubric) -> None:
    levels = ("pass", "merit", "distinction")
    graded = {check for level in levels for check, _, _ in _checks(rubric, level)}
    assert graded == {check.id for check in rubric.checks}
    for artifact in rubric.artifacts:
        assert getattr(artifact, "path", "").startswith("outputs/"), artifact.id


def test_the_hand_in_chapter_names_every_artifact_and_reflection(rubric: Rubric) -> None:
    hand_in = HAND_IN.read_text(encoding="utf-8")
    flat = " ".join(hand_in.split())
    for artifact in rubric.artifacts:
        folder = "/".join(getattr(artifact, "path", "").split("/")[:2])
        assert folder in hand_in, artifact.id
    for reflection in rubric.reflections:
        assert f"## {reflection.id}" in hand_in, reflection.id
        assert " ".join(reflection.prompt.split()) in flat, reflection.id


def test_the_readme_lists_every_artifact(rubric: Rubric) -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for artifact in rubric.artifacts:
        folder = "/".join(getattr(artifact, "path", "").split("/")[:2])
        assert folder in readme, artifact.id
