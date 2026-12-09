# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The diagnosis sheet: its template, validation, marking against the answer key and published schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from benchtop_core.errors import BenchtopError
from benchtop_lab.clinic import FAULTS, assign
from benchtop_lab.clinic.diagnosis import (
    EVIDENCE_WORDS,
    FIX_WORDS,
    LABELS,
    CaseAnswer,
    DiagnosisSheet,
    load_sheet,
    mark,
    template,
)

SEED = 7
LONG = " ".join(["word"] * EVIDENCE_WORDS)


def _answers(seed: int, *, vision: bool = False, shift: int = 0) -> dict[str, CaseAnswer]:
    """Answers naming each case's fault (or, with `shift`, the fault of the case `shift` places on)."""
    key = assign(seed, vision=vision)
    return {
        case.label: CaseAnswer(diagnosis=key[(i + shift) % len(key)].fault.id, evidence=LONG, fix=LONG)
        for i, case in enumerate(key)
    }


def test_the_template_is_a_valid_empty_sheet_for_the_seed() -> None:
    text = template(SEED)
    sheet = DiagnosisSheet.model_validate(yaml.safe_load(text))
    assert (sheet.seed, sheet.vision) == (SEED, False)
    assert tuple(sheet.cases) == LABELS
    assert all(answer == CaseAnswer() for answer in sheet.cases.values())
    marking = mark(sheet)
    assert (marking.correct, marking.answered, marking.explained(1), marking.fixes_described(1)) == (
        0,
        0,
        0,
        0,
    )
    for fault in FAULTS.values():  # every option is listed, by number and id
        assert f"#   {fault.number}  {fault.id}" in text
    assert "clinic-diagnoses.schema.json" in text.splitlines()[0]


def test_the_vision_template_says_so_and_bad_seeds_are_refused() -> None:
    assert "vision: true" in template(SEED, vision=True)
    with pytest.raises(ValueError, match="whole number"):
        template(-1)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("action-lag", "action-lag"),
        ("  Action-Lag ", "action-lag"),
        (7, "action-lag"),
        ("7", "action-lag"),
        (1, "calibration-offset"),
        (9, "flipped-gripper"),
        (None, None),
        ("", None),
        ("   ", None),
    ],
)
def test_a_diagnosis_is_a_fault_id_or_its_option_number(given: object, expected: str | None) -> None:
    assert CaseAnswer.model_validate({"diagnosis": given}).diagnosis == expected


@pytest.mark.parametrize("given", [0, 10, -1, "lag", "action lag", True, 7.0, ["action-lag"]])
def test_anything_else_is_refused_with_the_options(given: object) -> None:
    with pytest.raises(ValidationError) as error:
        CaseAnswer.model_validate({"diagnosis": given})
    if not isinstance(given, (bool, float, list)):
        assert "7 action-lag" in str(error.value)


def test_unknown_labels_and_fields_are_refused() -> None:
    with pytest.raises(ValidationError, match="case-7"):
        DiagnosisSheet.model_validate({"seed": 1, "cases": {"case-7": {}}})
    with pytest.raises(ValidationError, match="diagnosys"):
        DiagnosisSheet.model_validate({"seed": 1, "cases": {"case-1": {"diagnosys": "action-lag"}}})
    with pytest.raises(ValidationError):
        DiagnosisSheet.model_validate({"seed": -1})


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("seed", [0, SEED, 12345])
def test_the_right_answers_score_six_and_shifted_answers_score_none(seed: int, *, vision: bool) -> None:
    right = mark(DiagnosisSheet(seed=seed, vision=vision, cases=_answers(seed, vision=vision)))
    assert right.correct == right.answered == right.explained(EVIDENCE_WORDS) == 6
    assert right.fixes_described(FIX_WORDS) == 6
    assert [case.label for case in right.cases] == list(LABELS)
    shifted = mark(DiagnosisSheet(seed=seed, vision=vision, cases=_answers(seed, vision=vision, shift=1)))
    assert shifted.correct == 0  # six different faults: every answer names another case's fault
    assert shifted.answered == 6


def test_the_vision_case_is_in_the_key_only_with_vision() -> None:
    assert "camera-moved" in {c.fault.id for c in mark(DiagnosisSheet(seed=SEED, vision=True)).cases}
    assert "camera-moved" not in {c.fault.id for c in mark(DiagnosisSheet(seed=SEED)).cases}


def test_one_wrong_or_missing_answer_costs_one() -> None:
    answers = _answers(SEED)
    first = assign(SEED)[0]
    wrong = next(f for f in FAULTS if f != first.fault.id)
    one_wrong = answers | {first.label: CaseAnswer(diagnosis=wrong, evidence=LONG)}
    assert mark(DiagnosisSheet(seed=SEED, cases=one_wrong)).correct == 5
    missing = {label: answer for label, answer in answers.items() if label != first.label}
    marking = mark(DiagnosisSheet(seed=SEED, cases=missing))
    assert (marking.correct, marking.answered) == (5, 5)


def test_another_seeds_key_does_not_pass() -> None:
    """Answers copied from another learner's key are marked against this sheet's own seed."""
    marks = [
        mark(DiagnosisSheet(seed=seed, cases=_answers(SEED))).correct for seed in range(20) if seed != SEED
    ]
    assert max(marks) < 6


def test_evidence_and_fixes_count_words_not_characters() -> None:
    short = " ".join(["word"] * (EVIDENCE_WORDS - 1))
    padded = "- " * 200 + short  # list markers and punctuation are not words
    answers = {
        label: CaseAnswer(diagnosis=answer.diagnosis, evidence=padded, fix=" ".join(["x"] * (FIX_WORDS - 1)))
        for label, answer in _answers(SEED).items()
    }
    marking = mark(DiagnosisSheet(seed=SEED, cases=answers))
    assert (marking.explained(EVIDENCE_WORDS), marking.fixes_described(FIX_WORDS)) == (0, 0)
    assert marking.explained(EVIDENCE_WORDS - 1) == 6


def test_evidence_without_a_diagnosis_does_not_count_as_explained() -> None:
    answers = {label: CaseAnswer(evidence=LONG, fix=LONG) for label in LABELS}
    marking = mark(DiagnosisSheet(seed=SEED, cases=answers))
    assert (marking.explained(1), marking.fixes_described(1), marking.correct) == (0, 6, 0)


def test_load_sheet_reads_a_filled_template(tmp_path: Path) -> None:
    key = assign(SEED)
    text = template(SEED).replace(
        "  case-1:\n    diagnosis:          # a fault id or its number\n    evidence: >-\n",
        f"  case-1:\n    diagnosis: {key[0].fault.number}\n    evidence: >-\n      {LONG}\n",
    )
    path = tmp_path / "diagnoses.yaml"
    path.write_text(text, encoding="utf-8")
    sheet = load_sheet(path)
    assert sheet.cases["case-1"].diagnosis == key[0].fault.id
    assert sheet.cases["case-1"].evidence == LONG
    assert mark(sheet).correct == 1


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (None, "does not exist"),
        ("seed: [unclosed\n", "not valid YAML"),
        ("seed: 1\nseed: 2\n", "twice|not valid YAML"),
        ("schema_version: 1\nseed: 1\ncases:\n  case-1: {diagnosis: lag}\n", "not one of the options"),
        ("seed: 1\n", "schema_version"),
    ],
)
def test_load_sheet_says_what_is_wrong_and_what_to_do(tmp_path: Path, text: str | None, match: str) -> None:
    path = tmp_path / "diagnoses.yaml"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(BenchtopError, match=match) as error:
        load_sheet(path)
    assert "benchtop clinic sheet" in error.value.fix


def test_the_published_sheet_schema_is_current_and_describes_every_field(tmp_path: Path) -> None:
    from jsonschema import Draft202012Validator

    from benchtop_lab.clinic.schema import json_schema, main, render_schema

    published = Path(__file__).resolve().parents[3] / "docs" / "reference" / "schemas"
    assert main(["--check", "--out", str(published)]) == 0, "run: uv run python -m benchtop_lab.clinic.schema"
    assert main(["--out", str(tmp_path)]) == 0
    written = tmp_path / "clinic-diagnoses.schema.json"
    assert written.read_text(encoding="utf-8") == render_schema("clinic-diagnoses")
    schema = json_schema("clinic-diagnoses")
    Draft202012Validator.check_schema(schema)
    assert schema["required"][0] == "schema_version"
    for owner in [schema, *schema.get("$defs", {}).values()]:
        for field, spec in owner.get("properties", {}).items():
            assert spec.get("description"), f"{owner.get('title')}.{field}"
    validator = Draft202012Validator(schema)
    validator.validate(yaml.safe_load(template(SEED)))
    filled = json.loads(DiagnosisSheet(seed=SEED, cases=_answers(SEED)).model_dump_json())
    validator.validate(filled)
    for given in (7, "7"):
        validator.validate({"schema_version": 1, "seed": 1, "cases": {"case-1": {"diagnosis": given}}})
    for bad in ({"diagnosis": "lag"}, {"diagnosis": 10}, {"diagnosis": "10"}, {"diagnosys": "action-lag"}):
        assert not validator.is_valid({"schema_version": 1, "seed": 1, "cases": {"case-1": bad}})


def test_blank_fields_and_cases_mean_not_answered_yet() -> None:
    lines = ["schema_version: 1", "seed: 3", "cases:", "  case-1:", "  case-2:", "    diagnosis: 7"]
    text = "\n".join([*lines, "    evidence:", "    fix:", ""])
    sheet = DiagnosisSheet.model_validate(yaml.safe_load(text))
    assert sheet.cases["case-1"] == CaseAnswer()
    assert sheet.cases["case-2"] == CaseAnswer(diagnosis="action-lag")
    assert DiagnosisSheet.model_validate(yaml.safe_load("schema_version: 1\nseed: 3\ncases:\n")).cases == {}


@pytest.mark.parametrize(
    "document",
    [
        {"seed": True},
        {"seed": "7"},
        {"seed": 7.0},
        {"seed": 7, "vision": "yes"},
        {"seed": 7, "vision": 1},
        {"seed": 7, "cases": ["case-1"]},
    ],
)
def test_loose_seeds_and_vision_flags_are_refused(document: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DiagnosisSheet.model_validate({"schema_version": 1, **document})
