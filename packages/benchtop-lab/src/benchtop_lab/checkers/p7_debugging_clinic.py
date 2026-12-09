# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P7 checker: measures a debugging-clinic hand-in's checks from its diagnosis sheet (ADR-058).

| Check | Measured as |
| --- | --- |
| `diagnoses_correct` | cases in `outputs/diagnoses.yaml` whose multiple-choice answer names their fault |
| `diagnoses_explained` | cases with a diagnosis and at least `EVIDENCE_WORDS` words of evidence |
| `fixes_described` | cases with at least `FIX_WORDS` words describing the fix |
| `fixes_restored` | no value yet: needs the clinic's deployment harness (S57, ADR-058) |

The answer key is recomputed from the sheet's seed (`benchtop_lab.clinic.assign`). When the generated case
folders are in `outputs/cases/`, their `case.json` files must agree with the sheet's seed and `--vision`, so
a typo in the seed cannot silently mark the sheet against someone else's cases. The details never say which
diagnoses are wrong, only how many. (Editing one answer at a time and re-grading still reveals whether that
answer was right; like the public code of the key, that is covered by the honour system, ADR-058.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured, Measurement
from benchtop_lab.clinic.diagnosis import EVIDENCE_WORDS, FIX_WORDS, LABELS, load_sheet, mark

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_lab.clinic.diagnosis import DiagnosisSheet

__all__ = ["CASES", "CHECKS", "SHEET", "disagreement", "measure"]

SHEET: Final = "outputs/diagnoses.yaml"
"""The diagnosis sheet, relative to the hand-in folder."""

CASES: Final = "outputs/cases"
"""Where chapter 1 generates the six case folders, relative to the hand-in folder."""

CHECKS: Final = ("diagnoses_correct", "diagnoses_explained", "fixes_described", "fixes_restored")
"""The rubric's checks, in its order."""

_NOT_MEASURED: Final = (
    "the clinic's deployment harness is not released yet; it will grade your fixed policy in each case's own "
    "deployment against its clean baseline. Until then this check has no value and Merit cannot be reached; "
    "describe each fix in your sheet meanwhile"
)


def _say(error: BenchtopError) -> str:
    return f"{error.what} Next: {error.fix}" if error.fix else error.what


def _unmeasured(why: str) -> Measurement:
    checks = [Measured(check, None, why) for check in CHECKS[:-1]]
    return Measurement((*checks, Measured("fixes_restored", None, _NOT_MEASURED)))


def disagreement(sheet: DiagnosisSheet, hand_in: Path) -> str | None:
    """Why the sheet does not belong to the generated cases in `outputs/cases/`, or `None` if it does.

    Case folders that are missing are not a problem (the sheet is then marked on its own seed); a case
    folder whose `case.json` cannot be read, is a clean variant, or names another seed or `--vision` is.
    """
    from benchtop_lab.clinic.models import CASE_FILE, CaseFile  # noqa: PLC0415

    for label in LABELS:
        path = hand_in / CASES / label / CASE_FILE
        if not path.is_file():
            continue
        try:
            case = CaseFile.model_validate_json(path.read_bytes())
        except (OSError, ValueError) as error:
            return f"{CASES}/{label}/{CASE_FILE} is not a readable case file ({type(error).__name__})"
        if case.variant != "case":
            return f"{CASES}/{label} is a clean variant, not an assigned case; generate without --clean"
        if (case.seed, case.vision) != (sheet.seed, sheet.vision):
            ours = f"{sheet.seed}{' with --vision' if sheet.vision else ''}"
            theirs = f"{case.seed}{' with --vision' if case.vision else ''}"
            return (
                f"{SHEET} says seed {ours}, but {CASES}/{label} was generated from seed {theirs}; "
                "set `seed:` and `vision:` in the sheet to the values you generated your cases with"
            )
    return None


def measure(project: Path, hand_in: Path) -> Measurement:
    """Measure P7's checks from a hand-in folder.

    Args:
        project: The project folder (`projects/p7_debugging_clinic`); P7's answer key is computed, not read.
        hand_in: The learner's folder, holding `outputs/diagnoses.yaml` and, usually, `outputs/cases/`.

    Returns:
        The four checks in the rubric's order. Without a readable sheet, or with a sheet that disagrees with
        the generated cases, none has a value and each says what to do next.
    """
    path = hand_in / SHEET
    if not path.is_file():
        return _unmeasured(
            f"no `{SHEET}`: write it from the template (`benchtop clinic sheet`, P7 chapter 1)"
        )
    try:
        sheet = load_sheet(path)
    except BenchtopError as error:
        return _unmeasured(_say(error))
    problem = disagreement(sheet, hand_in)
    if problem:
        return _unmeasured(problem)
    marking = mark(sheet)
    total = len(marking.cases)
    unanswered = total - marking.answered
    left = f"; {unanswered} left without a diagnosis" if unanswered else ""
    seed = f"seed {sheet.seed}{', --vision' if sheet.vision else ''}"
    explained, described = marking.explained(EVIDENCE_WORDS), marking.fixes_described(FIX_WORDS)
    return Measurement(
        (
            Measured(
                "diagnoses_correct",
                float(marking.correct),
                f"{marking.correct} of {total} diagnoses in {SHEET} match the answer key for {seed}{left} "
                "(which ones is not shown)",
            ),
            Measured(
                "diagnoses_explained",
                float(explained),
                f"{explained} of {total} diagnoses have at least {EVIDENCE_WORDS} words of evidence",
            ),
            Measured(
                "fixes_described",
                float(described),
                f"{described} of {total} cases describe a fix in at least {FIX_WORDS} words",
            ),
            Measured("fixes_restored", None, _NOT_MEASURED),
        )
    )
