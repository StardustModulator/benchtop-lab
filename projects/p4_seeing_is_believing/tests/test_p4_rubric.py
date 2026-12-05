# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P4's rubric: valid, in step with the S40 measurement rubric and thresholds, and described truthfully."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import yaml

from benchtop_grade.documents import load_rubric
from benchtop_grade.grading import find_rubric
from benchtop_grade.models.criteria import ArtifactCriterion, MetricCriterion, ReflectionCriterion
from benchtop_grade.models.rubric import ComparisonArtifact

if TYPE_CHECKING:
    import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
RUBRIC: Final = PROJECT / "rubric.yaml"
PRACTICE: Final = PROJECT / "practice.yaml"
MEASUREMENT: Final = ROOT / "baselines" / "calibration" / "rubrics" / "p4-exam100.yaml"
THRESHOLDS: Final = ROOT / "baselines" / "calibration" / "thresholds.json"


def _raw(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def test_the_rubric_loads_and_keeps_the_measured_project_id() -> None:
    rubric = load_rubric(RUBRIC)
    assert rubric.project == "p4_seeing_is_believing"  # the exam seeds derive from it (S40)
    assert rubric.exam_salt is None
    assert rubric.policies == ["act_vision", "act_front_only"]
    assert rubric.primary_policy == "act_vision"


def test_the_exam_matches_the_measurement_rubric() -> None:
    ours, measured = _raw(RUBRIC), _raw(MEASUREMENT)
    for key in ("project", "task", "policy_inputs", "image_size", "suites"):
        assert ours[key] == measured[key], key
    for level in ("pass", "merit"):
        metric = [c for c in ours["grades"][level] if "metric" in c]
        stripped = [{k: v for k, v in c.items() if k != "policy"} for c in metric]
        assert stripped == measured["grades"][level], level


def test_the_bars_are_the_provisional_thresholds() -> None:
    table = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["projects"]["p4_seeing_is_believing"]
    entries = {t["id"]: t for t in table}
    rubric = load_rubric(RUBRIC)
    pass_bar, merit_bar = rubric.grades.pass_[0], rubric.grades.merit[0]
    assert isinstance(pass_bar, MetricCriterion)
    assert isinstance(merit_bar, MetricCriterion)
    nominal = entries["vision_nominal"]
    assert (pass_bar.op, pass_bar.value) == (nominal["op"], nominal["value"])
    merit = entries["vision_robustness_mean"]
    assert (merit_bar.op, merit_bar.value, merit_bar.aggregate) == (merit["op"], merit["value"], "mean")
    assert {entry["status"] for entry in entries.values()} == {"provisional"}
    assert "PROVISIONAL" in RUBRIC.read_text(encoding="utf-8")


def test_no_object_poses_and_both_bars_grade_the_two_camera_policy() -> None:
    rubric = load_rubric(RUBRIC)
    assert "environment_state" not in rubric.policy_inputs
    assert {"front", "wrist"} <= set(rubric.policy_inputs)
    criteria = (*rubric.grades.pass_, *rubric.grades.merit)
    metric = [c for c in criteria if isinstance(c, MetricCriterion)]
    assert metric
    assert {c.policy for c in metric} == {"act_vision"}
    assert all(s.split == "exam" and s.episodes == 100 for s in rubric.suites)


def test_distinction_is_the_ablation_on_every_suite_and_its_analysis() -> None:
    rubric = load_rubric(RUBRIC)
    (comparison,) = [a for a in rubric.artifacts if isinstance(a, ComparisonArtifact)]
    assert comparison.policies == ("act_vision", "act_front_only")
    assert comparison.suites == [s.id for s in rubric.suites]
    kinds = {type(c) for c in rubric.grades.distinction}
    assert kinds == {ArtifactCriterion, ReflectionCriterion}


def test_practice_uses_validation_seeds_under_the_exam_conditions() -> None:
    practice, exam = load_rubric(PRACTICE), load_rubric(RUBRIC)
    assert practice.project == exam.project
    assert (practice.policy_inputs, practice.image_size, practice.policies) == (
        exam.policy_inputs,
        exam.image_size,
        exam.policies,
    )
    assert {s.split for s in practice.suites} == {"val"}
    exam_suites = {s.id: s.perturbation for s in exam.suites}
    for suite in practice.suites:
        if suite.id in exam_suites:
            assert suite.perturbation == exam_suites[suite.id], suite.id
    assert {s.id for s in practice.suites} - set(exam_suites) == {"textures"}


def test_the_lesson_states_the_rubric_numbers() -> None:
    rubric = load_rubric(RUBRIC)
    words = {
        c.reflection: c.min_words
        for c in (*rubric.grades.merit, *rubric.grades.distinction)
        if isinstance(c, ReflectionCriterion)
    }
    index = (PROJECT / "lesson" / "index.md").read_text(encoding="utf-8")
    hand_in = (PROJECT / "lesson" / "06-grade-and-hand-in.md").read_text(encoding="utf-8")
    assert "lower bound ≥ 60&nbsp;%" in index
    assert "mean lower bound ≥ 40&nbsp;%" in index
    for reflection, minimum in words.items():
        assert f"≥ {minimum}&nbsp;words" in index, reflection
        assert re.search(rf"^## {reflection}$", hand_in, re.M), reflection
        assert f"at least {minimum} words" in hand_in, reflection
    assert {r.id for r in rubric.reflections} == set(words)


def test_every_grade_command_in_the_lesson_finds_its_rubric_from_the_project_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(PROJECT)  # where the lesson says every command runs
    commands = [
        match[1]
        for page in sorted((PROJECT / "lesson").glob("*.md"))
        for match in re.finditer(r"uv run benchtop grade (\S+)", page.read_text(encoding="utf-8"))
    ]
    assert commands, "the lesson grades something"
    for target in commands:
        assert find_rubric(target).resolve() in {RUBRIC, PRACTICE}, target


def test_practice_runs_thirty_episodes_per_suite() -> None:
    assert {s.episodes for s in load_rubric(PRACTICE).suites} == {30}
