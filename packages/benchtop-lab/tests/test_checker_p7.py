# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P7 checker: measures the diagnosis sheet, checks it against the cases, keeps the key secret."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchtop_lab.checkers import checker_for
from benchtop_lab.checkers.p7_debugging_clinic import CASES, CHECKS, SHEET, measure
from benchtop_lab.clinic import CASE_FILE, FAULTS, CaseFile, Deployment, assign
from benchtop_lab.clinic.diagnosis import EVIDENCE_WORDS, FIX_WORDS

SEED = 7
PROJECT = Path(__file__).resolve().parents[3] / "projects" / "p7_debugging_clinic"


def _write_sheet(
    hand_in: Path, answers: dict[str, dict[str, object]], *, seed: int = SEED, vision: bool = False
) -> None:
    path = hand_in / SHEET
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema_version": 1, "seed": seed, "vision": vision, "cases": answers}
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _right(
    seed: int = SEED, *, evidence: int = EVIDENCE_WORDS, fix: int = FIX_WORDS
) -> dict[str, dict[str, object]]:
    return {
        case.label: {
            "diagnosis": case.fault.number,
            "evidence": " ".join(["seen"] * evidence),
            "fix": " ".join(["done"] * fix),
        }
        for case in assign(seed)
    }


def _case_file(
    hand_in: Path, label: str, *, seed: int = SEED, vision: bool = False, variant: str = "case"
) -> Path:
    folder = hand_in / CASES / label
    folder.mkdir(parents=True, exist_ok=True)
    case = CaseFile(
        label=label,
        seed=seed,
        vision=vision,
        variant=variant,  # type: ignore[arg-type]
        instruction="Pick up the cube and place it in the box.",
        episodes=10,
        digest="0" * 64,
        deployment=Deployment(task="pick_place", environment_state=("cube.x",)),
        generator="0.0.0",
    )
    path = folder / CASE_FILE
    path.write_text(case.model_dump_json(), encoding="utf-8")
    return path


def _values(hand_in: Path) -> dict[str, float | None]:
    return {item.check: item.value for item in measure(PROJECT, hand_in).checks}


def test_the_checker_is_registered_and_reports_the_rubric_checks_in_order(tmp_path: Path) -> None:
    assert checker_for("p7_debugging_clinic") is not None
    measurement = checker_for("p7_debugging_clinic")(PROJECT, tmp_path)  # type: ignore[misc]
    assert tuple(item.check for item in measurement.checks) == CHECKS


def test_without_a_sheet_nothing_is_measured_and_the_next_step_is_named(tmp_path: Path) -> None:
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values == {}
    assert "benchtop clinic sheet" in measurement.notes["diagnoses_correct"]
    assert "P7 chapter 1" in measurement.notes["diagnoses_correct"]
    assert "deployment harness is not released yet" in measurement.notes["fixes_restored"]


def test_a_right_and_complete_sheet_measures_six_six_six(tmp_path: Path) -> None:
    _write_sheet(tmp_path, _right())
    assert _values(tmp_path) == {
        "diagnoses_correct": 6.0,
        "diagnoses_explained": 6.0,
        "fixes_described": 6.0,
        "fixes_restored": None,
    }


def test_short_answers_are_right_but_not_explained(tmp_path: Path) -> None:
    _write_sheet(tmp_path, _right(evidence=EVIDENCE_WORDS - 1, fix=FIX_WORDS - 1))
    values = _values(tmp_path)
    assert (values["diagnoses_correct"], values["diagnoses_explained"], values["fixes_described"]) == (
        6,
        0,
        0,
    )


def test_wrong_and_missing_answers_are_counted_without_saying_which(tmp_path: Path) -> None:
    answers = _right()
    key = assign(SEED)
    answers[key[0].label]["diagnosis"] = key[1].fault.id  # wrong
    del answers[key[2].label]  # not answered
    _write_sheet(tmp_path, answers)
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values["diagnoses_correct"] == 4
    note = measurement.notes["diagnoses_correct"]
    assert "4 of 6" in note
    assert "1 left without a diagnosis" in note
    for fault in FAULTS:  # nothing names a fault or says which case is wrong
        assert all(fault not in text for text in measurement.notes.values())
    for case in key:
        assert case.label not in note


def test_a_sheet_marked_against_another_seed_does_not_pass(tmp_path: Path) -> None:
    _write_sheet(tmp_path, _right(SEED), seed=SEED + 1)
    assert (_values(tmp_path)["diagnoses_correct"] or 0) < 5


def test_matching_case_folders_are_accepted(tmp_path: Path) -> None:
    _write_sheet(tmp_path, _right())
    for case in assign(SEED):
        _case_file(tmp_path, case.label)
    assert _values(tmp_path)["diagnoses_correct"] == 6


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"seed": SEED + 1}, "generated from seed 8"),
        ({"vision": True}, "with --vision"),
        ({"variant": "clean"}, "clean variant"),
    ],
)
def test_a_sheet_that_disagrees_with_the_generated_cases_is_not_marked(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    _write_sheet(tmp_path, _right())
    _case_file(tmp_path, "case-3", **kwargs)  # type: ignore[arg-type]
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values == {}
    assert match in measurement.notes["diagnoses_correct"]


def test_an_unreadable_case_file_is_reported(tmp_path: Path) -> None:
    _write_sheet(tmp_path, _right())
    _case_file(tmp_path, "case-2").write_text("{not json", encoding="utf-8")
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values == {}
    assert "case-2/case.json is not a readable case file" in measurement.notes["diagnoses_explained"]


def test_an_invalid_sheet_says_what_is_wrong_and_what_to_do(tmp_path: Path) -> None:
    answers = _right()
    answers["case-1"]["diagnosis"] = "the camera"
    _write_sheet(tmp_path, answers)
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values == {}
    note = measurement.notes["diagnoses_correct"]
    assert "not one of the options" in note
    assert "Next:" in note


def test_case_folders_that_are_partly_present_are_checked_one_by_one(tmp_path: Path) -> None:
    """Only the folders present are compared; a missing case folder is not a problem."""
    _write_sheet(tmp_path, _right())
    _case_file(tmp_path, "case-1")
    assert _values(tmp_path)["diagnoses_correct"] == 6
    _case_file(tmp_path, "case-6", seed=SEED + 2)
    assert _values(tmp_path)["diagnoses_correct"] is None
