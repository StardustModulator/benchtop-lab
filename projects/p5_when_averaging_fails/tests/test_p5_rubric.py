# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P5's rubric: valid, in step with the S40 measurement rubric and thresholds, and described truthfully."""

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
MEASUREMENT: Final = ROOT / "baselines" / "calibration" / "rubrics" / "p5-exam100.yaml"
THRESHOLDS: Final = ROOT / "baselines" / "calibration" / "thresholds.json"


def _raw(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def test_the_rubric_loads_and_keeps_the_measured_project_id() -> None:
    rubric = load_rubric(RUBRIC)
    assert rubric.project == "p5_when_averaging_fails"  # the exam seeds derive from it (S40)
    assert rubric.exam_salt is None
    assert rubric.task == "obstacle_place"
    assert rubric.policies == ["diffusion", "act"]
    assert rubric.primary_policy == "diffusion"


def test_the_exam_matches_the_measurement_rubric() -> None:
    ours, measured = _raw(RUBRIC), _raw(MEASUREMENT)
    for key in ("project", "task", "image_size", "suites"):
        assert ours[key] == measured[key], key
    for level in ("pass", "merit"):
        metric = [c for c in ours["grades"][level] if "metric" in c]
        stripped = [{k: v for k, v in c.items() if k != "policy"} for c in metric]
        assert stripped == measured["grades"][level], level


def test_the_inputs_are_the_measured_ones_plus_the_cpu_paths_object_poses() -> None:
    """ADR-056: the GPU path sees what the reference measurement sees; the CPU path may read the poses."""
    ours, measured = _raw(RUBRIC), _raw(MEASUREMENT)
    assert set(ours["policy_inputs"]) == {*measured["policy_inputs"], "environment_state"}
    assert "ADR-056" in RUBRIC.read_text(encoding="utf-8")
    assert "environment_state" in (PROJECT / "lesson" / "05-train-both.md").read_text(encoding="utf-8")


def test_the_bars_are_the_provisional_thresholds() -> None:
    table = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["projects"]["p5_when_averaging_fails"]
    entries = {t["id"]: t for t in table}
    rubric = load_rubric(RUBRIC)
    (pass_bar,) = rubric.grades.pass_
    low, high = (c for c in rubric.grades.merit if isinstance(c, MetricCriterion))
    assert isinstance(pass_bar, MetricCriterion)
    assert (pass_bar.metric, pass_bar.op, pass_bar.value) == (
        "success_lb95",
        entries["diffusion_nominal"]["op"],
        entries["diffusion_nominal"]["value"],
    )
    for criterion, entry, aggregate in ((low, "route_share_min", "min"), (high, "route_share_max", "max")):
        assert criterion.metric == "route_share"
        assert criterion.group_by == "route"
        assert (criterion.op, criterion.value, criterion.aggregate) == (
            entries[entry]["op"],
            entries[entry]["value"],
            aggregate,
        )
    assert {entry["status"] for entry in entries.values()} == {"provisional"}
    assert "PROVISIONAL" in RUBRIC.read_text(encoding="utf-8")


def test_every_bar_grades_diffusion_policy_on_the_exam() -> None:
    rubric = load_rubric(RUBRIC)
    criteria = (*rubric.grades.pass_, *rubric.grades.merit)
    metric = [c for c in criteria if isinstance(c, MetricCriterion)]
    assert len(metric) == 3
    assert {c.policy for c in metric} == {"diffusion"}
    assert all(s.split == "exam" and s.episodes == 100 for s in rubric.suites)


def test_the_metric_tools_band_is_the_rubrics() -> None:
    source = (PROJECT / "mode_coverage.py").read_text(encoding="utf-8")
    low, high = (c for c in load_rubric(RUBRIC).grades.merit if isinstance(c, MetricCriterion))
    assert f"BAND = ({low.value}, {high.value})" in source


def test_distinction_is_the_comparison_with_act_and_its_analysis() -> None:
    rubric = load_rubric(RUBRIC)
    (comparison,) = [a for a in rubric.artifacts if isinstance(a, ComparisonArtifact)]
    assert comparison.policies == ("diffusion", "act")
    assert comparison.suites == [s.id for s in rubric.suites]
    kinds = {type(c) for c in rubric.grades.distinction}
    assert kinds == {ArtifactCriterion, ReflectionCriterion}


def test_practice_uses_validation_seeds_under_the_exam_conditions() -> None:
    practice, exam = load_rubric(PRACTICE), load_rubric(RUBRIC)
    assert practice.project == exam.project
    assert (practice.task, practice.policy_inputs, practice.image_size, practice.policies) == (
        exam.task,
        exam.policy_inputs,
        exam.image_size,
        exam.policies,
    )
    assert [(s.id, s.split, s.episodes) for s in practice.suites] == [("nominal", "val", 30)]
    assert practice.grades.pass_ == exam.grades.pass_
    metric_merit = [c for c in exam.grades.merit if isinstance(c, MetricCriterion)]
    assert practice.grades.merit == metric_merit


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
    assert "between 25&nbsp;% and 75&nbsp;%" in index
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
    assert {"practice.yaml", "."} <= set(commands)
    for target in commands:
        assert find_rubric(target).resolve() in {RUBRIC, PRACTICE}, target
