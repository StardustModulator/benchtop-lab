# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The diagnosis sheet: a learner's answer for each assigned case (PLAN §5.3 P7, ADR-059).

PLAN asks for "a diagnosis (multiple choice + free text)" for each of the six cases. The sheet is one YAML
file, `outputs/diagnoses.yaml` in the P7 project folder, written from a template by `benchtop clinic sheet`:

```yaml
schema_version: 1
kind: benchtop-clinic-diagnoses
seed: 7            # the seed your cases were generated from
vision: false      # true if you generated them with --vision
cases:
  case-1:
    diagnosis: action-lag      # a fault id from `benchtop clinic list`, or its number (7)
    evidence: >-
      What you looked at and what it showed.
    fix: >-
      What you changed, and how you checked that it worked.
```

`mark(sheet)` recomputes the answer key from the seed (`benchtop_lab.clinic.assign`) and says, for each
case, whether the multiple-choice answer is right and how many words of evidence and fix it has. Marking is
pure; the P7 checker (`benchtop_lab.checkers.p7_debugging_clinic`) reads the file and grades the counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import Field, WithJsonSchema, field_validator

from benchtop_core.schema import StrictModel, VersionedModel
from benchtop_data.schemas import SCHEMA_BASE_URL
from benchtop_grade.scoring import count_words
from benchtop_lab.clinic.assign import CASES_PER_LEARNER, assign
from benchtop_lab.clinic.faults import FAULTS, Fault

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "EVIDENCE_WORDS",
    "FIX_WORDS",
    "LABELS",
    "SCHEMA_NAME",
    "SHEET_FIX",
    "CaseAnswer",
    "DiagnosisSheet",
    "MarkedCase",
    "Marking",
    "load_sheet",
    "mark",
    "template",
]

LABELS: Final = tuple(f"case-{number}" for number in range(1, CASES_PER_LEARNER + 1))
"""The six case labels, in order."""

SCHEMA_NAME: Final = "clinic-diagnoses"
"""The name of the sheet's published JSON Schema (`docs/reference/schemas/clinic-diagnoses.schema.json`)."""

EVIDENCE_WORDS: Final = 30
"""Words of evidence a diagnosis needs to count as explained (PLAN: "multiple choice + free text")."""

FIX_WORDS: Final = 20
"""Words a fix description needs to count as described."""

_BY_NUMBER: Final = {fault.number: fault for fault in FAULTS.values()}
_OPTIONS: Final = ", ".join(f"{fault.number} {fault.id}" for fault in FAULTS.values())


class CaseAnswer(StrictModel):
    """The answer for one case.

    Attributes:
        diagnosis: What is wrong: a fault id from `benchtop clinic list` (`action-lag`) or its option
            number (`7`). Leave it empty while you are still working on the case.
        evidence: In your own words, what you looked at and what it showed (graded for length; read by
            whoever marks your work).
        fix: What you changed to fix it, and how you checked that success came back.
    """

    diagnosis: Annotated[
        str | None,
        WithJsonSchema(
            {
                "description": (
                    "What is wrong: a fault id as `benchtop clinic list` prints it, or its option number. "
                    "The sheet also accepts an id in other letter cases; empty means not answered yet."
                ),
                "anyOf": [
                    {"enum": list(FAULTS)},
                    {"type": "integer", "minimum": 1, "maximum": len(FAULTS)},
                    {"type": "string", "pattern": f"^[1-{len(FAULTS)}]$"},
                    {"type": "null"},
                ],
            }
        ),
    ] = None
    evidence: str = ""
    fix: str = ""

    @field_validator("evidence", "fix", mode="before")
    @classmethod
    def _blank_is_empty(cls, value: object) -> object:
        """A field left blank in YAML (`evidence:` with nothing after it) is empty text, not an error."""
        return "" if value is None else value

    @field_validator("diagnosis", mode="before")
    @classmethod
    def _fault_id(cls, value: object) -> object:
        """Accept an option number or a fault id (any case, surrounding spaces ignored); store the id."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            if value in _BY_NUMBER:
                return _BY_NUMBER[value].id
            msg = f"there is no option {value}; the options are {_OPTIONS}"
            raise ValueError(msg)
        if isinstance(value, str):
            text = value.strip().lower()
            if text.isdigit() and int(text) in _BY_NUMBER:
                return _BY_NUMBER[int(text)].id
            if text in FAULTS:
                return text
            msg = f"{value!r} is not one of the options: {_OPTIONS}"
            raise ValueError(msg)
        msg = f"a diagnosis is a fault id or its number, got {value!r}"
        raise ValueError(msg)


class DiagnosisSheet(VersionedModel):
    """A learner's diagnoses of their six clinic cases (`outputs/diagnoses.yaml`).

    Attributes:
        schema_version: Version of this document's format.
        kind: Always `benchtop-clinic-diagnoses`.
        seed: The seed the cases were generated from (`benchtop clinic generate --seed`).
        vision: Whether they were generated with `--vision` (the optional filmed case).
        cases: Case label (`case-1` … `case-6`) → its answer. A case left out counts as not answered.
    """

    schema_version: Literal[1] = 1
    kind: Literal["benchtop-clinic-diagnoses"] = "benchtop-clinic-diagnoses"
    seed: int = Field(ge=0, le=2**63 - 1, strict=True)
    vision: bool = Field(default=False, strict=True)
    cases: dict[str, CaseAnswer] = Field(default_factory=dict)

    @field_validator("cases", mode="before")
    @classmethod
    def _blank_cases(cls, value: object) -> object:
        """`cases:` or `case-1:` left blank in YAML means not answered yet, not an error."""
        if value is None:
            return {}
        if isinstance(value, dict):
            return {label: {} if answer is None else answer for label, answer in value.items()}
        return value

    @field_validator("cases")
    @classmethod
    def _known_labels(cls, value: dict[str, CaseAnswer]) -> dict[str, CaseAnswer]:
        unknown = sorted(set(value) - set(LABELS))
        if unknown:
            msg = f"unknown case label(s) {', '.join(unknown)}; the labels are {', '.join(LABELS)}"
            raise ValueError(msg)
        return value


@dataclass(frozen=True, slots=True)
class MarkedCase:
    """One case of a sheet, marked against the answer key.

    Attributes:
        label: The case label.
        fault: The fault the case carries (the answer key).
        answer: The fault the learner named, or `None` if they gave none.
        evidence_words: Words of evidence (`benchtop_grade.scoring.count_words`).
        fix_words: Words describing the fix.
    """

    label: str
    fault: Fault
    answer: Fault | None
    evidence_words: int
    fix_words: int

    @property
    def correct(self) -> bool:
        """Whether the multiple-choice diagnosis names the case's fault."""
        return self.answer is not None and self.answer.id == self.fault.id


@dataclass(frozen=True, slots=True)
class Marking:
    """A whole sheet, marked: one `MarkedCase` per assigned case, in label order."""

    cases: tuple[MarkedCase, ...]

    @property
    def correct(self) -> int:
        """Cases whose diagnosis names their fault."""
        return sum(case.correct for case in self.cases)

    @property
    def answered(self) -> int:
        """Cases with a diagnosis at all."""
        return sum(case.answer is not None for case in self.cases)

    def explained(self, min_words: int) -> int:
        """Cases with a diagnosis and at least `min_words` words of evidence."""
        return sum(case.answer is not None and case.evidence_words >= min_words for case in self.cases)

    def fixes_described(self, min_words: int) -> int:
        """Cases with at least `min_words` words describing a fix."""
        return sum(case.fix_words >= min_words for case in self.cases)


def mark(sheet: DiagnosisSheet) -> Marking:
    """Mark a sheet against the answer key its seed gives.

    Args:
        sheet: The learner's sheet.

    Returns:
        One marked case per assigned case (all six, answered or not), in label order.
    """
    marked = []
    for case in assign(sheet.seed, vision=sheet.vision):
        answer = sheet.cases.get(case.label, CaseAnswer())
        marked.append(
            MarkedCase(
                label=case.label,
                fault=case.fault,
                answer=FAULTS[answer.diagnosis] if answer.diagnosis else None,
                evidence_words=count_words(answer.evidence),
                fix_words=count_words(answer.fix),
            )
        )
    return Marking(tuple(marked))


SHEET_FIX: Final = (
    "write it from the template with `uv run benchtop clinic sheet --seed N --out outputs/diagnoses.yaml` "
    "(add --vision if you generated your cases with it) and fill in each case."
)


def load_sheet(path: Path) -> DiagnosisSheet:
    """Read and validate a diagnosis sheet.

    Raises:
        BenchtopError: If the file is missing, is not valid YAML, repeats a key or does not validate (an
            unknown fault id, label or field is named with its location).
    """
    from benchtop_grade.documents import load_yaml_document  # noqa: PLC0415

    return load_yaml_document(DiagnosisSheet, path, what="Diagnosis sheet", fix=SHEET_FIX)


def template(seed: int, *, vision: bool = False) -> str:
    """The text of an empty diagnosis sheet for a seed, listing the nine options in a comment.

    Args:
        seed: The seed the cases were generated from.
        vision: Whether they were generated with `--vision`.

    Raises:
        ValueError: If the seed is out of range (as `assign` says).
    """
    assign(seed, vision=vision)  # validates the seed with the same message as `generate`
    options = "\n".join(f"#   {fault.number}  {fault.id:<20} {fault.option}" for fault in FAULTS.values())
    cases = "\n".join(
        f"  {label}:\n    diagnosis:          # a fault id or its number\n    evidence: >-\n    fix: >-"
        for label in LABELS
    )
    return (
        f"# yaml-language-server: $schema={SCHEMA_BASE_URL}{SCHEMA_NAME}.schema.json\n"
        "# Your diagnosis of each clinic case (P7). For every case, name the fault (multiple choice),\n"
        f"# then say in your own words what evidence pinned it (at least {EVIDENCE_WORDS} words) and how\n"
        f"# you fixed it (at least {FIX_WORDS} words). Indent your text under `evidence: >-` and `fix: >-`.\n"
        "# The options (`uv run benchtop clinic list`):\n"
        f"{options}\n"
        "schema_version: 1\n"
        "kind: benchtop-clinic-diagnoses\n"
        f"seed: {seed}\n"
        f"vision: {'true' if vision else 'false'}\n"
        "cases:\n"
        f"{cases}\n"
    )
