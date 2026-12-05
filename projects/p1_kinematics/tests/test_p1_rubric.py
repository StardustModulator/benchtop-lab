# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's rubric.yaml grades PLAN §5.3's criteria with the calibrated values of thresholds.json (ADR-047)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import CheckCriterion, MetricCriterion, ReflectionCriterion, Rubric

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
THRESHOLDS = ROOT / "baselines" / "calibration" / "thresholds.json"
# thresholds.json id -> the rubric criterion that applies it: a check id, or a suite's success_lb95.
APPLIED_BY = {
    "fk_max_error_mm": ("check", "fk_max_error_mm"),
    "ik_median_error_mm": ("check", "ik_median_error_mm"),
    "ik_within_1cm": ("check", "ik_within_1cm"),
    "expert_nominal": ("suite", "nominal"),
    "expert_object_mass": ("suite", "mass"),
    "expert_friction": ("suite", "friction"),
}


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _criteria(rubric: Rubric, level: str) -> list[object]:
    return [criterion for lvl, criterion in rubric.grades.by_level() if lvl == level]


def _thresholds() -> list[dict[str, object]]:
    data = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    entries = data["projects"]["p1_kinematics"]
    assert isinstance(entries, list)
    return entries


def test_the_rubric_names_this_folder_and_grades_an_expert_on_pick_lift(rubric: Rubric) -> None:
    assert rubric.project == PROJECT.name == "p1_kinematics"
    assert rubric.task == "pick_lift"
    assert rubric.grades_policy is True
    assert rubric.policy_inputs == ["state", "environment_state"]
    assert {s.id: s.episodes for s in rubric.suites} == {
        "nominal": 100,
        "mass": 100,
        "friction": 100,
        "noise": 100,
    }
    assert all(s.split == "exam" for s in rubric.suites)


def test_the_merit_suites_perturb_mass_and_friction_at_severity_2(rubric: Rubric) -> None:
    perturbed = {s.id: s.perturbation for s in rubric.suites if s.perturbation is not None}
    assert {k: (p.family, p.severity) for k, p in perturbed.items()} == {
        "mass": ("object_mass", 2),
        "friction": ("friction", 2),
        "noise": ("action_noise", 2),
    }
    assert rubric.suite("nominal").perturbation is None


@pytest.mark.parametrize("entry", _thresholds(), ids=lambda e: str(e["id"]))
def test_every_calibrated_p1_threshold_is_applied_with_its_value_and_level(
    rubric: Rubric, entry: dict[str, object]
) -> None:
    kind, ref = APPLIED_BY[str(entry["id"])]
    found = []
    for criterion in _criteria(rubric, str(entry["level"])):
        if kind == "check" and isinstance(criterion, CheckCriterion) and criterion.check == ref:
            found.append((criterion.op, criterion.value))
        if (
            kind == "suite"
            and isinstance(criterion, MetricCriterion)
            and criterion.suite == ref
            and criterion.metric == "success_lb95"
        ):
            found.append((criterion.op, criterion.value))
    assert found == [(entry["op"], entry["value"])]
    assert entry["status"] == "calibrated"


def test_no_criterion_goes_beyond_the_calibrated_thresholds_and_the_analysis(rubric: Rubric) -> None:
    graded = len([c for lvl, c in rubric.grades.by_level() if lvl in {"pass", "merit"}])
    assert graded == len(APPLIED_BY)
    distinction = _criteria(rubric, "distinction")
    assert [(c.reflection, c.min_words) for c in distinction if isinstance(c, ReflectionCriterion)] == [
        ("failure_modes", 200)
    ]
    assert len(distinction) == 1


def test_the_noise_suite_is_measured_but_never_thresholded(rubric: Rubric) -> None:
    suites = {c.suite for _, c in rubric.grades.by_level() if isinstance(c, MetricCriterion)}
    assert "noise" not in suites


def test_every_check_has_a_unit_or_is_a_share(rubric: Rubric) -> None:
    assert {c.id: c.unit for c in rubric.checks} == {
        "fk_max_error_mm": "mm",
        "ik_median_error_mm": "mm",
        "ik_within_1cm": None,
    }


def test_the_practice_sweep_is_a_valid_rubric_on_the_same_exam_seeds() -> None:
    sweep = load_rubric(PROJECT / "evidence" / "noise-sweep.yaml")
    assert sweep.salt == load_rubric(PROJECT / "rubric.yaml").salt
    families = {(s.perturbation.family, s.perturbation.severity) for s in sweep.suites if s.perturbation}
    assert families == {(f, n) for f in ("action_noise", "latency") for n in (1, 2, 3)}


def test_the_practice_rubric_uses_validation_seeds_and_the_noise_perturbation(rubric: Rubric) -> None:
    practice = load_rubric(PROJECT / "practice.yaml")
    assert practice.project == rubric.project
    assert practice.task == rubric.task
    assert practice.policy_inputs == rubric.policy_inputs
    assert {s.split for s in practice.suites} == {"val"}
    noise = next(s for s in rubric.suites if s.id == "noise")
    practice_noise = next(s for s in practice.suites if s.id == "noise2")
    assert practice_noise.perturbation == noise.perturbation
    sweep = load_rubric(PROJECT / "evidence" / "noise-sweep.yaml")
    perturbations = {s.id: s.perturbation for s in sweep.suites}
    assert {s.id: s.perturbation for s in practice.suites if s.perturbation} == perturbations
    # Its one criterion is the nominal rate an exam Pass needs: 92 of 100 clears a lower bound of 0.85.
    (criterion,) = [c for _, c in practice.grades.by_level()]
    assert isinstance(criterion, MetricCriterion)
    assert (criterion.suite, criterion.metric, criterion.value) == ("nominal", "success_rate", 0.92)
