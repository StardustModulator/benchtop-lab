# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P7's rubric.yaml grades the diagnosis sheet with PLAN §5.3's bars, through the registered checker."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ArtifactCriterion, CheckCriterion, ReflectionCriterion, Rubric
from benchtop_lab.checkers.p7_debugging_clinic import CHECKS, SHEET
from benchtop_lab.cli import app
from benchtop_lab.clinic import assign
from benchtop_lab.clinic.diagnosis import EVIDENCE_WORDS, FIX_WORDS

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
SEED = 7


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _criteria(rubric: Rubric, level: str) -> list[object]:
    return [criterion for lvl, criterion in rubric.grades.by_level() if lvl == level]


def test_the_rubric_names_this_folder_and_grades_no_policy(rubric: Rubric) -> None:
    assert rubric.project == PROJECT.name == "p7_debugging_clinic"
    assert rubric.grades_policy is False
    assert rubric.suites == []


def test_the_checks_are_the_checkers_in_its_order(rubric: Rubric) -> None:
    assert tuple(check.id for check in rubric.checks) == CHECKS


def test_the_check_descriptions_state_the_checkers_word_counts(rubric: Rubric) -> None:
    descriptions = {check.id: check.description for check in rubric.checks}
    assert f"at least {EVIDENCE_WORDS} words" in descriptions["diagnoses_explained"]
    assert f"at least {FIX_WORDS} words" in descriptions["fixes_described"]


def test_pass_is_five_of_six_diagnoses_each_with_evidence(rubric: Rubric) -> None:
    passing = _criteria(rubric, "pass")
    assert {(c.check, c.op, c.value) for c in passing if isinstance(c, CheckCriterion)} == {
        ("diagnoses_correct", ">=", 5),
        ("diagnoses_explained", ">=", 6),
    }
    assert {c.artifact for c in passing if isinstance(c, ArtifactCriterion)} == {"diagnoses"}


def test_merit_is_four_restored_fixes_and_distinction_a_new_case(rubric: Rubric) -> None:
    merit = _criteria(rubric, "merit")
    assert {(c.check, c.op, c.value) for c in merit if isinstance(c, CheckCriterion)} == {
        ("fixes_restored", ">=", 4),
        ("fixes_described", ">=", 4),
    }
    assert {(c.reflection, c.min_words) for c in merit if isinstance(c, ReflectionCriterion)} == {
        ("method", 150)
    }
    distinction = _criteria(rubric, "distinction")
    assert {c.artifact for c in distinction if isinstance(c, ArtifactCriterion)} == {"new_case"}
    assert {(c.reflection, c.min_words) for c in distinction if isinstance(c, ReflectionCriterion)} == {
        ("new_case", 200)
    }
    artifacts = {artifact.id: getattr(artifact, "path", None) for artifact in rubric.artifacts}
    assert artifacts == {"diagnoses": SHEET, "new_case": "outputs/new-case.patch"}


def test_the_fix_bar_is_the_provisional_threshold() -> None:
    thresholds = json.loads((ROOT / "baselines/calibration/thresholds.json").read_text(encoding="utf-8"))
    (entry,) = thresholds["projects"]["p7_debugging_clinic"]
    assert (entry["id"], entry["level"], entry["value"], entry["status"]) == (
        "fix_restores_within",
        "merit",
        0.1,
        "provisional",
    )
    assert "within 10 percentage points" in next(
        c.description for c in load_rubric(PROJECT / "rubric.yaml").checks if c.id == "fixes_restored"
    )


def _hand_in(folder: Path, *, wrong: int = 0) -> None:
    shutil.copy(PROJECT / "rubric.yaml", folder / "rubric.yaml")
    cases = {}
    key = assign(SEED)
    for number, case in enumerate(key):
        fault = key[(number + 1) % len(key)].fault if number < wrong else case.fault
        cases[case.label] = {
            "diagnosis": fault.id,
            "evidence": " ".join(["observed"] * EVIDENCE_WORDS),
            "fix": " ".join(["changed"] * FIX_WORDS),
        }
    (folder / "outputs").mkdir()
    sheet = {"schema_version": 1, "seed": SEED, "vision": False, "cases": cases}
    (folder / SHEET).write_text(yaml.safe_dump(sheet, sort_keys=False), encoding="utf-8")
    words = " ".join(["word"] * 200)
    (folder / "reflections.md").write_text(
        f"## method\n\n{words}\n\n## new_case\n\n{words}\n", encoding="utf-8"
    )


def _grade(folder: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.chdir(folder)
    result = CliRunner().invoke(app, ["grade", "."])
    assert result.exit_code in {0, 1}, result.output
    path = folder / "outputs/benchtop/grade/p7_debugging_clinic/results.json"
    grade: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))["grade"]
    return grade


def test_benchtop_grade_passes_a_right_sheet_and_explains_why_merit_is_out_of_reach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hand_in(tmp_path)
    grade = _grade(tmp_path, monkeypatch)
    assert grade["level"] == "pass"
    criteria = grade["criteria"]
    assert isinstance(criteria, list)
    unmet = {json.dumps(item["criterion"], sort_keys=True) for item in criteria if not item["met"]}
    assert unmet == {
        json.dumps({"check": "fixes_restored", "op": ">=", "value": 4.0}, sort_keys=True),
        json.dumps({"artifact": "new_case"}, sort_keys=True),
    }


def test_benchtop_grade_fails_a_sheet_with_two_wrong_diagnoses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hand_in(tmp_path, wrong=2)
    assert _grade(tmp_path, monkeypatch)["level"] == "fail"


def test_benchtop_grade_passes_a_sheet_with_one_wrong_diagnosis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hand_in(tmp_path, wrong=1)
    # one wrong answer: case-1 names case-2's fault, so five of six are right
    assert _grade(tmp_path, monkeypatch)["level"] == "pass"
