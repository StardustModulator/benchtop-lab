# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Comparisons between policies, criterion results and the grade they earn (ARCHITECTURE §5.2)."""

from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from benchtop_core.schema import StrictModel
from benchtop_grade.models._common import TOLERANCE, Fraction, Identifier, PolicyName
from benchtop_grade.models.criteria import (
    CheckCriterion,
    Criterion,
    GradeLevel,
    MetricCriterion,
    ReflectionCriterion,
    compare,
)

__all__ = ["AchievedLevel", "Comparison", "CriterionResult", "Grade", "achieved_level"]

AchievedLevel = Literal["fail", "pass", "merit", "distinction"]
"""The grade earned; `fail` means the Pass criteria were not all met."""


class Comparison(StrictModel):
    """The difference in success rate between two policies on the same suite and seeds (PLAN §7.5).

    Attributes:
        suite_id: The suite both policies ran.
        policy_a: First policy.
        policy_b: Second policy.
        rate_a: Success rate of `policy_a`.
        rate_b: Success rate of `policy_b`.
        diff: `rate_a - rate_b`.
        diff_lb95: Lower bound of the 95% Newcombe interval of the difference, as
            `benchtop_core.stats.newcombe_interval` computes it from the two suite results (to within 1e-4).
        diff_ub95: Upper bound of that interval. The policies differ only if it excludes zero.
    """

    suite_id: Identifier
    policy_a: PolicyName
    policy_b: PolicyName
    rate_a: Fraction
    rate_b: Fraction
    diff: Annotated[float, Field(ge=-1.0, le=1.0)]
    diff_lb95: Annotated[float, Field(ge=-1.0, le=1.0)]
    diff_ub95: Annotated[float, Field(ge=-1.0, le=1.0)]

    @model_validator(mode="after")
    def _check_values(self) -> Self:
        if self.policy_a == self.policy_b:
            msg = f"comparison on `{self.suite_id}` compares `{self.policy_a}` with itself"
            raise ValueError(msg)
        if abs(self.diff - (self.rate_a - self.rate_b)) > TOLERANCE:
            msg = f"comparison on `{self.suite_id}`: diff {self.diff} is not rate_a - rate_b"
            raise ValueError(msg)
        if not self.diff_lb95 - TOLERANCE <= self.diff <= self.diff_ub95 + TOLERANCE:
            msg = (
                f"comparison on `{self.suite_id}`: [{self.diff_lb95}, {self.diff_ub95}] does not contain diff"
            )
            raise ValueError(msg)
        return self


class CriterionResult(StrictModel):
    """Whether one rubric criterion was met.

    Attributes:
        level: The grade level the criterion belongs to.
        criterion: The criterion, as written in the rubric.
        met: Whether it was met.
        observed: The measured value (metric, check value or word count), if any.
        detail: One plain-language sentence for the report, e.g. "lower bound 0.64 ≥ 0.60 on 100 episodes".
    """

    level: GradeLevel
    criterion: Criterion
    met: bool
    observed: float | None = None
    detail: Annotated[str, StringConstraints(max_length=1000)] = ""

    @model_validator(mode="after")
    def _check_met(self) -> Self:
        criterion, observed = self.criterion, self.observed
        if observed is None:
            return self
        if isinstance(criterion, MetricCriterion | CheckCriterion):
            expected = compare(observed, criterion.op, criterion.value)
            rule = f"{observed} {criterion.op} {criterion.value}"
        elif isinstance(criterion, ReflectionCriterion):
            expected = observed >= criterion.min_words
            rule = f"{observed:g} words >= {criterion.min_words}"
        else:
            return self
        if self.met != expected:
            msg = f"met is {self.met} but the observed value says {expected} ({rule})"
            raise ValueError(msg)
        return self


def achieved_level(criteria: Iterable[CriterionResult]) -> AchievedLevel:
    """Return the highest grade whose criteria, and every lower level's, are all met.

    Levels are cumulative (PLAN §7.2): Merit requires Pass and Distinction requires Merit. A level with no
    criteria cannot be earned.

    Args:
        criteria: The criterion results of a run.

    Returns:
        `fail`, `pass`, `merit` or `distinction`.
    """
    results = list(criteria)
    achieved: AchievedLevel = "fail"
    for level in ("pass", "merit", "distinction"):
        at_level = [result for result in results if result.level == level]
        if not at_level or not all(result.met for result in at_level):
            break
        achieved = level
    return achieved


class Grade(StrictModel):
    """The grade of a run and the criterion results it was derived from.

    Attributes:
        level: The grade earned; always `achieved_level(criteria)`.
        criteria: One result per rubric criterion, Pass first.
    """

    level: AchievedLevel
    criteria: list[CriterionResult]

    @model_validator(mode="after")
    def _check_level(self) -> Self:
        expected = achieved_level(self.criteria)
        if self.level != expected:
            msg = f"grade level is `{self.level}` but the criterion results earn `{expected}`"
            raise ValueError(msg)
        return self
