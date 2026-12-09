# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Grade criteria: the requirements a rubric lists for Pass, Merit and Distinction (ARCHITECTURE §5.1).

A criterion's kind is decided by its key: `metric` (a threshold on a suite metric), `artifact` (a file or
comparison the learner produces), `reflection` (a written answer) or `check` (a project-specific measurement).
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import Discriminator, Field, Tag, model_validator

from benchtop_core.schema import StrictModel
from benchtop_grade.models._common import Identifier, PolicyName

__all__ = [
    "GROUP_TASKS",
    "METRIC_TASKS",
    "Aggregate",
    "ArtifactCriterion",
    "CheckCriterion",
    "Comparator",
    "Criterion",
    "GradeLevel",
    "GroupBy",
    "MetricCriterion",
    "ReflectionCriterion",
    "SuiteMetric",
    "compare",
]

Comparator = Literal[">=", ">", "<=", "<"]
GradeLevel = Literal["pass", "merit", "distinction"]
Aggregate = Literal["mean", "min", "max"]
GroupBy = Literal["instruction", "named_object", "route"]
"""How a criterion splits a suite's episodes before combining them with `aggregate`.

- `instruction`: by the exact instruction text (`sort` words each cube four ways, so up to 16 groups).
- `named_object`: by the cube the instruction names (`sort`: `red`, `green`, `blue`, `yellow`), so "every
  instruction" in P6's Merit bar means every colour, however it was worded (ADR-057).
- `route`: by the way around the wall (`obstacle_place`).
"""

SuiteMetric = Literal[
    "success_lb95",
    "success_rate",
    "success_ub95",
    "wrong_object_rate",
    "collision_rate",
    "drop_rate",
    "route_share",
]
"""Metrics a criterion can threshold, all fractions in [0, 1].

- `success_lb95` / `success_ub95`: the bounds of the 95% Wilson interval of the success rate. Thresholds use
  the lower bound unless a criterion says otherwise (ADR-006).
- `success_rate`: the point estimate, successes / episodes.
- `wrong_object_rate` (`sort`), `collision_rate` (`obstacle_place`, any contact with the wall) and `drop_rate`
  (grasping tasks): the fraction of episodes in which it happened.
- `route_share` (`obstacle_place`, with `group_by: route`): the fraction of *successful* episodes that took
  each route.
"""

METRIC_TASKS: Final[Mapping[str, frozenset[str]]] = {
    "wrong_object_rate": frozenset({"sort"}),
    "collision_rate": frozenset({"obstacle_place"}),
    "drop_rate": frozenset({"pick_lift", "pick_place", "sort", "stack", "obstacle_place"}),
    "route_share": frozenset({"obstacle_place"}),
}
GROUP_TASKS: Final[Mapping[str, frozenset[str]]] = {
    "route": frozenset({"obstacle_place"}),
    "instruction": frozenset({"sort"}),
    "named_object": frozenset({"sort"}),
}
"""Tasks each `group_by` applies to: only `obstacle_place` has routes, only `sort` varies its instruction."""


def compare(observed: float, op: str, threshold: float) -> bool:
    """Return whether `observed op threshold` holds, e.g. `compare(0.64, ">=", 0.60)` is `True`.

    Args:
        observed: The measured value.
        op: One of `>=`, `>`, `<=`, `<`.
        threshold: The criterion's value.

    Returns:
        The comparison's result.

    Raises:
        ValueError: `op` is not a known comparator.
    """
    match op:
        case ">=":
            return observed >= threshold
        case ">":
            return observed > threshold
        case "<=":
            return observed <= threshold
        case "<":
            return observed < threshold
    msg = f"unknown comparator {op!r}; expected >=, >, <= or <"
    raise ValueError(msg)


class MetricCriterion(StrictModel):
    """A threshold on a suite metric, e.g. `{suite: nominal, metric: success_lb95, op: ">=", value: 0.60}`.

    Attributes:
        suite: The suite to measure. Give exactly one of `suite` and `suites`.
        suites: Several suites, combined with `aggregate` (e.g. the mean lower bound across three suites).
        metric: What to measure (see `SuiteMetric`).
        op: How the measured value must compare to `value`.
        value: The threshold, a fraction in [0, 1].
        aggregate: How to combine several suites, groups or policies into one number: `mean`, `min` or
            `max`.
        group_by: Measure the metric per instruction text, per named cube or per route (see `GroupBy`), then
            combine the groups with `aggregate` (`min` means "every group must meet the threshold").
        policy: Which named policy is measured; defaults to the rubric's first policy.
        policies: Several named policies, each measured, then combined with `aggregate`: `max` means "the
            better of them", e.g. P3's Pass bar on the better of an MLP and an ACT policy. Give at most one
            of `policy` and `policies`; `policies` needs a single `suite` and no `group_by`.
    """

    suite: Identifier | None = None
    suites: Annotated[list[Identifier], Field(min_length=2)] | None = None
    metric: SuiteMetric
    op: Comparator
    value: Annotated[float, Field(ge=0.0, le=1.0)]
    aggregate: Aggregate | None = None
    group_by: GroupBy | None = None
    policy: PolicyName | None = None
    policies: Annotated[list[PolicyName], Field(min_length=2)] | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if (self.suite is None) == (self.suites is None):
            msg = "give exactly one of `suite` (one suite) or `suites` (a list of two or more)"
            raise ValueError(msg)
        if self.suites is not None and len(set(self.suites)) != len(self.suites):
            msg = f"`suites` lists a suite twice: {self.suites}"
            raise ValueError(msg)
        if self.policy is not None and self.policies is not None:
            msg = "give at most one of `policy` (one policy) or `policies` (a list of two or more)"
            raise ValueError(msg)
        if self.policies is not None and len(set(self.policies)) != len(self.policies):
            msg = f"`policies` lists a policy twice: {self.policies}"
            raise ValueError(msg)
        if self.policies is not None and (self.suites is not None or self.group_by is not None):
            # One `aggregate` cannot say both "the better policy" and "every suite (or group)": a `max` over
            # every suite of every policy would be the best single suite, not the better policy.
            msg = (
                "`policies` combines one suite's value per policy; it cannot be used with `suites` or "
                "`group_by`. Write one criterion per suite instead"
            )
            raise ValueError(msg)
        combines = self.suites is not None or self.group_by is not None or self.policies is not None
        if combines and self.aggregate is None:
            msg = "several suites, groups or policies need `aggregate: mean`, `min` or `max` to combine them"
            raise ValueError(msg)
        if not combines and self.aggregate is not None:
            msg = (
                "`aggregate` needs `suites` (two or more), `group_by` or `policies` (two or more): "
                "one suite has nothing to combine"
            )
            raise ValueError(msg)
        if self.metric == "route_share" and self.group_by != "route":
            msg = "`route_share` is measured per route: add `group_by: route`"
            raise ValueError(msg)
        return self

    @property
    def suite_ids(self) -> tuple[str, ...]:
        """The suites this criterion measures, in order."""
        return (self.suite,) if self.suite is not None else tuple(self.suites or ())


class ArtifactCriterion(StrictModel):
    """Requires an artifact the learner produces, e.g. `{artifact: scaling_plot}`.

    Attributes:
        artifact: Id of an entry in the rubric's `artifacts`.
    """

    artifact: Identifier


class ReflectionCriterion(StrictModel):
    """Requires a written answer, e.g. `{reflection: scaling_explanation, min_words: 150}`.

    Attributes:
        reflection: Id of an entry in the rubric's `reflections`.
        min_words: Fewest words the answer must have.
    """

    reflection: Identifier
    min_words: Annotated[int, Field(ge=1, le=5000)] = 1


class CheckCriterion(StrictModel):
    """A threshold on a project-specific check, e.g. `{check: fk_error_mm, op: "<", value: 1.0}`.

    Attributes:
        check: Id of an entry in the rubric's `checks`.
        op: How the check's value must compare to `value`.
        value: The threshold, in the check's unit.
    """

    check: Identifier
    op: Comparator
    value: float


_CRITERION_KEYS: Final = ("metric", "artifact", "reflection", "check")


def _criterion_kind(value: object) -> str | None:
    if isinstance(value, StrictModel):
        return {
            MetricCriterion: "<metric>",
            ArtifactCriterion: "<artifact>",
            ReflectionCriterion: "<reflection>",
            CheckCriterion: "<check>",
        }.get(type(value))
    if not isinstance(value, Mapping):
        return None
    present = [key for key in _CRITERION_KEYS if key in value]
    return f"<{present[0]}>" if len(present) == 1 else None


Criterion = Annotated[
    Annotated[MetricCriterion, Tag("<metric>")]
    | Annotated[ArtifactCriterion, Tag("<artifact>")]
    | Annotated[ReflectionCriterion, Tag("<reflection>")]
    | Annotated[CheckCriterion, Tag("<check>")],
    Discriminator(
        _criterion_kind,
        custom_error_type="criterion_kind",
        custom_error_message=(
            "a criterion needs exactly one of `metric` (with `suite`), `artifact`, `reflection` or `check`"
        ),
    ),
]
"""One requirement of a grade level; its kind is decided by which key it has."""
