# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0's rubric.yaml is a valid checks-only rubric (ADR-052) whose thresholds are PLAN §5.3's."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ArtifactCriterion, CheckCriterion, ReflectionCriterion, Rubric

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _criteria(rubric: Rubric, level: str) -> list[object]:
    return [criterion for lvl, criterion in rubric.grades.by_level() if lvl == level]


def test_the_rubric_names_this_folder_and_grades_no_policy(rubric: Rubric) -> None:
    assert rubric.project == PROJECT.name == "p0_setup"
    assert rubric.grades_policy is False
    assert rubric.suites == []
    assert rubric.policy_inputs == []


def test_pass_is_plan_5_3s_doctor_dataset_and_quiz(rubric: Rubric) -> None:
    checks = {(c.check, c.op, c.value) for c in _criteria(rubric, "pass") if isinstance(c, CheckCriterion)}
    assert checks == {
        ("doctor_failures", "<=", 0),
        ("dataset_episodes", ">=", 5),
        ("dataset_errors", "<=", 0),
        ("quiz_score", ">=", 80),
    }
    artifacts = {c.artifact for c in _criteria(rubric, "pass") if isinstance(c, ArtifactCriterion)}
    assert artifacts == {"doctor_report", "teleop_dataset"}


def test_merit_and_distinction_add_the_replay_and_the_written_analysis(rubric: Rubric) -> None:
    merit = _criteria(rubric, "merit")
    assert {c.artifact for c in merit if isinstance(c, ArtifactCriterion)} == {"replay_log"}
    assert {(c.check, c.op, c.value) for c in merit if isinstance(c, CheckCriterion)} == {
        ("replay_steps", ">=", 1)
    }
    assert {(c.reflection, c.min_words) for c in merit if isinstance(c, ReflectionCriterion)} == {
        ("replay", 60)
    }
    distinction = _criteria(rubric, "distinction")
    assert {(c.check, c.value) for c in distinction if isinstance(c, CheckCriterion)} == {
        ("quiz_score", 100),
        ("dataset_score", 90),
        ("dataset_by_hand", 5),
    }
    assert {(c.reflection, c.min_words) for c in distinction if isinstance(c, ReflectionCriterion)} == {
        ("contract", 150)
    }


def test_every_artifact_lives_in_the_ignored_outputs_folder(rubric: Rubric) -> None:
    for artifact in rubric.artifacts:
        path = getattr(artifact, "path", "")
        assert path.startswith("outputs/"), artifact.id
    ignored = (PROJECT.parents[1] / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"/projects/*/outputs/", "/projects/*/reflections.md", "/projects/*/checks.json"} <= set(ignored)


def test_the_lesson_names_every_artifact_check_and_reflection(rubric: Rubric) -> None:
    hand_in = (PROJECT / "lesson" / "07-quiz-and-hand-in.md").read_text(encoding="utf-8")
    for artifact in rubric.artifacts:
        assert getattr(artifact, "path", "").rstrip("/") in hand_in, artifact.id
    for reflection in rubric.reflections:
        assert f"## {reflection.id}" in hand_in, reflection.id
        assert " ".join(reflection.prompt.split()) in " ".join(hand_in.split()), reflection.id
