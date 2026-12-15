# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P7 checker: measures a debugging-clinic hand-in's checks from its diagnosis sheet (ADR-059).

| Check | Measured as |
| --- | --- |
| `diagnoses_correct` | cases in `outputs/diagnoses.yaml` whose multiple-choice answer names their fault |
| `diagnoses_explained` | cases with a diagnosis and at least `EVIDENCE_WORDS` words of evidence |
| `fixes_described` | cases with at least `FIX_WORDS` words describing the fix |
| `fixes_restored` | cases whose fixed policy succeeds within 10 points of the clean baseline (ADR-070) |

The answer key is recomputed from the sheet's seed (`benchtop_lab.clinic.assign`). When the generated case
folders are in `outputs/cases/`, their `case.json` files must agree with the sheet's seed and `--vision`, so
a typo in the seed cannot silently mark the sheet against someone else's cases. The details never say which
diagnoses are wrong, only how many. (Editing one answer at a time and re-grading still reveals whether that
answer was right; like the public code of the key, that is covered by the honour system, ADR-059.)

`fixes_restored` compares two records of `benchtop clinic deploy` per case: the learner's fixed policy
(`outputs/fixes/case-N/deployment.json`) and the clean baseline
(`outputs/clean/case-N-clean/deployment.json`), with `benchtop_lab.clinic.harness.compare` (ADR-070). The
records are trusted as written, like the rest of the hand-in (ADR-043); the checker refuses records it
cannot compare and says why.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured, Measurement
from benchtop_lab.clinic.diagnosis import EVIDENCE_WORDS, FIX_WORDS, LABELS, load_sheet, mark
from benchtop_lab.clinic.models import DEPLOYMENT_FILE

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_lab.clinic.diagnosis import DiagnosisSheet
    from benchtop_lab.clinic.harness import Verdict
    from benchtop_lab.clinic.models import DeploymentRecord

__all__ = ["CASES", "CHECKS", "CLEAN", "FIXES", "SHEET", "disagreement", "measure", "measure_restored"]

SHEET: Final = "outputs/diagnoses.yaml"
"""The diagnosis sheet, relative to the hand-in folder."""

CASES: Final = "outputs/cases"
"""Where chapter 1 generates the six case folders, relative to the hand-in folder."""

FIXES: Final = "outputs/fixes"
"""Where chapter 4 makes each fixed copy (`case-N`) and deploys its policy, relative to the hand-in folder."""

CLEAN: Final = "outputs/clean"
"""Where the clean variants (`case-N-clean`) and their baseline deployments are, relative to the hand-in."""

CHECKS: Final = ("diagnoses_correct", "diagnoses_explained", "fixes_described", "fixes_restored")
"""The rubric's checks, in its order."""

_NOT_DEPLOYED: Final = (
    f"no deployment records yet: deploy each fixed policy with `benchtop clinic deploy {FIXES}/case-N "
    f"--policy …` and put the clean baselines your instructor gives you in {CLEAN}/ (P7 chapter 4)"
)


def _say(error: BenchtopError) -> str:
    return f"{error.what} Next: {error.fix}" if error.fix else error.what


def _unmeasured(why: str) -> Measurement:
    checks = [Measured(check, None, why) for check in CHECKS[:-1]]
    return Measurement((*checks, Measured("fixes_restored", None, why)))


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
            measure_restored(sheet, hand_in),
        )
    )


def _record(path: Path) -> tuple[DeploymentRecord | None, str | None]:
    from benchtop_lab.clinic.models import DeploymentRecord  # noqa: PLC0415

    if not path.is_file():
        return None, None
    try:
        return DeploymentRecord.model_validate_json(path.read_bytes()), None
    except (OSError, ValueError) as error:
        return None, f"{path.name} is not a readable deployment record ({type(error).__name__})"


def _verdict(sheet: DiagnosisSheet, hand_in: Path, label: str) -> Verdict | None:
    """One case's verdict, or `None` when its fixed policy has not been deployed."""
    from benchtop_lab.clinic.harness import Verdict, compare  # noqa: PLC0415
    from benchtop_lab.clinic.models import CASE_FILE, CaseFile  # noqa: PLC0415

    fixed, problem = _record(hand_in / FIXES / label / DEPLOYMENT_FILE)
    if fixed is None:
        return Verdict(None, f"not compared: {problem}") if problem else None
    baseline, problem = _record(hand_in / CLEAN / f"{label}-clean" / DEPLOYMENT_FILE)
    if baseline is None:
        why = problem or f"no clean baseline in {CLEAN}/{label}-clean/{DEPLOYMENT_FILE}"
        return Verdict(None, f"not compared: {why}")
    if fixed.label != label or baseline.label != label:
        return Verdict(None, f"not compared: a record in {label}'s folder is of another case; deploy again")
    if (fixed.seed, fixed.vision) != (sheet.seed, sheet.vision):
        return Verdict(None, "not compared: the fixed policy was deployed in another seed's case")
    generated = hand_in / CASES / label / CASE_FILE
    if generated.is_file():
        try:
            if CaseFile.model_validate_json(generated.read_bytes()).deployment != fixed.deployment:
                return Verdict(None, "not compared: the deployment differs from the generated case's")
        except (OSError, ValueError):
            pass  # `disagreement` has already refused an unreadable case file
    return compare(fixed, baseline)


def measure_restored(sheet: DiagnosisSheet, hand_in: Path) -> Measured:
    """`fixes_restored`: the cases whose fixed policy is within the bar of the clean baseline.

    Args:
        sheet: The learner's sheet (its seed and `vision` say which cases the records must be of).
        hand_in: The hand-in folder, with `outputs/fixes/case-N/deployment.json` and
            `outputs/clean/case-N-clean/deployment.json`.

    Returns:
        The count out of 6, with each deployed case's two success rates (or why it was not compared); no
        value when no fixed policy has been deployed. The details never name a fault.
    """
    verdicts = {label: _verdict(sheet, hand_in, label) for label in LABELS}
    deployed = {label: verdict for label, verdict in verdicts.items() if verdict is not None}
    if not deployed:
        return Measured("fixes_restored", None, _NOT_DEPLOYED)
    restored = sum(verdict.restored is True for verdict in deployed.values())
    status = {True: "restored, ", False: "not restored, ", None: ""}
    lines = "; ".join(f"{label}: {status[v.restored]}{v.why}" for label, v in deployed.items())
    missing = len(LABELS) - len(deployed)
    rest = f"; {missing} not deployed" if missing else ""
    return Measured(
        "fixes_restored",
        float(restored),
        f"{restored} of {len(LABELS)} fixed policies within the bar of their clean baselines ({lines}{rest})",
    )
