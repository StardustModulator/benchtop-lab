# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6's rubrics: valid, in step with the S40 measurement rubric and thresholds, and described truthfully."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import yaml

from benchtop_grade.documents import load_rubric
from benchtop_grade.grading import find_rubric
from benchtop_grade.models.criteria import MetricCriterion, ReflectionCriterion

if TYPE_CHECKING:
    import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
RUBRIC: Final = PROJECT / "rubric.yaml"
PRACTICE: Final = PROJECT / "practice.yaml"
WARMUP: Final = PROJECT / "warmup.yaml"
MEASUREMENT: Final = ROOT / "baselines" / "calibration" / "rubrics" / "p6-exam100.yaml"
THRESHOLDS: Final = ROOT / "baselines" / "calibration" / "thresholds.json"


def _raw(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def test_the_rubric_loads_and_keeps_the_measured_project_id() -> None:
    rubric = load_rubric(RUBRIC)
    assert rubric.project == "p6_language_in_the_loop"  # the exam seeds derive from it (S40)
    assert rubric.exam_salt is None
    assert rubric.task == "sort"
    assert rubric.policies == ["smolvla"]


def test_the_exam_is_the_measurement_rubric_plus_the_held_out_wording() -> None:
    ours, measured = _raw(RUBRIC), _raw(MEASUREMENT)
    for key in ("project", "task", "policy_inputs", "image_size"):
        assert ours[key] == measured[key], key
    nominal, held_out = ours["suites"]
    assert [nominal] == measured["suites"]
    assert held_out == {**nominal, "id": "held_out", "instructions": "held_out"}
    for level in ("pass", "merit"):
        metric = [c for c in ours["grades"][level] if "metric" in c]
        stripped = [{k: v for k, v in c.items() if k != "policy"} for c in metric]
        assert stripped == measured["grades"][level], level


def test_the_bars_are_the_provisional_thresholds() -> None:
    table = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["projects"]["p6_language_in_the_loop"]
    entries = {t["id"]: t for t in table}
    rubric = load_rubric(RUBRIC)
    bars = [c for c in (*rubric.grades.pass_, *rubric.grades.merit) if isinstance(c, MetricCriterion)]
    by_metric: dict[tuple[str, str | None], MetricCriterion] = {(c.metric, c.group_by): c for c in bars}
    pairs = {
        "smolvla_nominal": ("success_lb95", None),
        "instruction_success_min": ("success_rate", "named_object"),
        "wrong_object_rate": ("wrong_object_rate", None),
    }
    for entry_id, key in pairs.items():
        criterion, entry = by_metric[key], entries[entry_id]
        assert (criterion.op, criterion.value) == (entry["op"], entry["value"]), entry_id
        assert entry["status"] == "provisional", entry_id
    assert by_metric[("success_rate", "named_object")].aggregate == "min"
    assert set(entries) == set(pairs)
    assert "PROVISIONAL" in RUBRIC.read_text(encoding="utf-8")


def test_the_policy_reads_cameras_state_and_words_but_no_object_poses() -> None:
    rubric = load_rubric(RUBRIC)
    assert set(rubric.policy_inputs) == {"state", "front", "wrist", "language"}
    criteria = (*rubric.grades.pass_, *rubric.grades.merit)
    metric = [c for c in criteria if isinstance(c, MetricCriterion)]
    assert {c.policy for c in metric} == {"smolvla"}
    assert {c.suite_ids[0] for c in metric} == {"nominal"}, "the bars are on the training wordings"
    assert all(s.split == "exam" and s.episodes == 100 for s in rubric.suites)


def test_distinction_is_the_held_out_analysis() -> None:
    rubric = load_rubric(RUBRIC)
    (criterion,) = rubric.grades.distinction
    assert isinstance(criterion, ReflectionCriterion)
    assert criterion.reflection == "paraphrases"
    assert {s.instructions for s in rubric.suites} == {None, "held_out"}


def test_practice_uses_validation_seeds_under_the_exam_conditions() -> None:
    practice, exam = load_rubric(PRACTICE), load_rubric(RUBRIC)
    assert practice.project == exam.project
    assert (practice.task, practice.policy_inputs, practice.image_size, practice.policies) == (
        exam.task,
        exam.policy_inputs,
        exam.image_size,
        exam.policies,
    )
    assert [(s.id, s.instructions) for s in practice.suites] == [(s.id, s.instructions) for s in exam.suites]
    assert {(s.split, s.episodes) for s in practice.suites} == {("val", 30)}
    assert practice.grades.pass_ == exam.grades.pass_
    metric = [c for c in exam.grades.merit if isinstance(c, MetricCriterion)]
    assert practice.grades.merit == metric


def test_the_warmup_grades_the_listeners_on_validation_seeds_from_object_poses() -> None:
    warmup = load_rubric(WARMUP)
    assert warmup.project == "p6_language_in_the_loop"
    assert warmup.policies == ["expert", "deaf", "swapped", "parrot"]
    assert "environment_state" in warmup.policy_inputs
    assert not {"front", "wrist"} & set(warmup.policy_inputs), "no camera: it runs on any laptop"
    assert [(s.id, s.split, s.episodes, s.instructions) for s in warmup.suites] == [
        ("nominal", "val", 40, None),
        ("held_out", "val", 40, "held_out"),
    ]


def test_the_lesson_states_the_rubric_numbers() -> None:
    rubric = load_rubric(RUBRIC)
    words = {
        c.reflection: c.min_words
        for c in (*rubric.grades.merit, *rubric.grades.distinction)
        if isinstance(c, ReflectionCriterion)
    }
    index = (PROJECT / "lesson" / "index.md").read_text(encoding="utf-8")
    hand_in = (PROJECT / "lesson" / "06-grade-and-hand-in.md").read_text(encoding="utf-8")
    assert "with a lower bound ≥ 50&nbsp;% on the nominal suite" in index
    assert "a success rate ≥ 40&nbsp;% for every colour named" in index
    assert "a wrong-object rate ≤ 10&nbsp;%" in index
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
        assert find_rubric(target).resolve() in {RUBRIC, PRACTICE, WARMUP}, target
