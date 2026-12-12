# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Project checkers: measure a hand-in's `checks` (the numbers a rubric's `check` criteria compare).

A project whose rubric has `checks` can register a checker here. `benchtop grade` then measures the values
from the learner's files instead of trusting a hand-written `checks.json`, writes them to the run folder's
`checks.json`, and grades them; `--batch` does the same for every submission. Projects without a checker
keep reading `checks.json` from the submission. P8 has a checker too: it recomputes the numbers `benchtop real
eval --checks` writes from the evaluation log itself (ADR-065).

A checker registered here reads files only: it never runs code from the submission, so it is safe on
untrusted hand-ins. A project whose checks are properties of learner code (P1's `fk()` and `ik()`) measures
them with a learner-run checker that is *not* registered here (`p1_kinematics`, ADR-061).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["CHECKERS", "Checker", "Measured", "Measurement", "checker_for"]


@dataclass(frozen=True)
class Measured:
    """One check's value, or why it has none.

    Attributes:
        check: The rubric's check id.
        value: The measured number; `None` when it could not be measured (the criterion is then not met).
        detail: What was measured and from which file, or what is missing and how to produce it.
    """

    check: str
    value: float | None
    detail: str


@dataclass(frozen=True)
class Measurement:
    """Everything a checker measured from one hand-in, in the rubric's check order."""

    checks: tuple[Measured, ...]

    @property
    def values(self) -> dict[str, float]:
        """Check id → value, for the checks that have one (what `checks.json` holds)."""
        return {item.check: item.value for item in self.checks if item.value is not None}

    @property
    def notes(self) -> dict[str, str]:
        """Check id → where its value came from, or why it has none and how to produce it."""
        return {item.check: item.detail for item in self.checks}


Checker = Callable[["Path", "Path"], Measurement]
"""`(project folder, hand-in folder) → Measurement`. The project folder holds the rubric and, for example,
the quiz key; the hand-in folder holds the learner's files (the same folder when learners grade their own
work)."""


def _p0(project: Path, hand_in: Path) -> Measurement:
    from benchtop_lab.checkers.p0_setup import measure  # noqa: PLC0415  (imports the dataset doctor)

    return measure(project, hand_in)


def _p2(project: Path, hand_in: Path) -> Measurement:
    from benchtop_lab.checkers.p2_demonstrations import measure  # noqa: PLC0415  (imports the dataset doctor)

    return measure(project, hand_in)


def _p3(project: Path, hand_in: Path) -> Measurement:
    from benchtop_lab.checkers.p3_first_policy import measure  # noqa: PLC0415  (imports the grader)

    return measure(project, hand_in)


def _p7(project: Path, hand_in: Path) -> Measurement:
    from benchtop_lab.checkers.p7_debugging_clinic import measure  # noqa: PLC0415  (imports the grader)

    return measure(project, hand_in)


def _p8(project: Path, hand_in: Path) -> Measurement:
    from benchtop_lab.checkers.p8_real_arm import measure  # noqa: PLC0415  (imports the doctor and the grader)

    return measure(project, hand_in)


CHECKERS: Final[Mapping[str, Checker]] = {
    "p0_setup": _p0,
    "p2_demonstrations": _p2,
    "p3_first_policy": _p3,
    "p7_debugging_clinic": _p7,
    "p8_real_arm": _p8,
}
"""Project id → its checker."""


def checker_for(project: str) -> Checker | None:
    """The checker registered for a project id, or `None`."""
    return CHECKERS.get(project)
