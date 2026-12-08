# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Number formatting and plain-language helpers shared by the Markdown and HTML report cards.

Typography follows the ui-excellence skill: a true minus sign (`−`), intervals as `0.82 [0.74, 0.88]`,
no-break spaces between a number and its unit. Everything here is pure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.stats import wilson_interval
from benchtop_grade.models import (
    ArtifactCriterion,
    CheckCriterion,
    Criterion,
    MetricCriterion,
    ReflectionCriterion,
)

if TYPE_CHECKING:
    from benchtop_grade.report.content import SuiteRow

__all__ = [
    "MINUS",
    "TARGET_HALF_WIDTH",
    "condition",
    "criterion_text",
    "episodes_for_half_width",
    "interval",
    "min_successes",
    "number",
    "signed",
]

MINUS: Final = "\N{MINUS SIGN}"
TARGET_HALF_WIDTH: Final = 0.05
"""The interval half-width the report says how many episodes would reach (±0.05, i.e. ±5 points)."""
MAX_EPISODES: Final = 10_000
"""The most episodes a suite can run (`benchtop_grade.grading.MAX_EPISODES`)."""

_METRIC_TEXT: Final = {
    "success_lb95": "Success lower bound",
    "success_rate": "Success rate",
    "success_ub95": "Success upper bound",
    "wrong_object_rate": "Wrong-object rate",
    "collision_rate": "Collision rate",
    "drop_rate": "Drop rate",
    "route_share": "Route share",
}
_POLICY_AGGREGATE: Final = {"max": "better of", "min": "worse of", "mean": "mean of"}
"""How a criterion over several policies reads: `max` is the better policy's value, `min` the worse one's."""
_OPS: Final = {">=": "\N{GREATER-THAN OR EQUAL TO}", "<=": "\N{LESS-THAN OR EQUAL TO}", ">": ">", "<": "<"}


def number(value: float, decimals: int = 2) -> str:
    """Format a number with a true minus sign, e.g. `−0.35`; `-0.00` prints as `0.00`."""
    text = f"{value:.{decimals}f}"
    if text.lstrip("-").strip("0.") == "":
        text = text.lstrip("-")
    return text.replace("-", MINUS)


def signed(value: float, decimals: int = 2) -> str:
    """Format a difference with its sign, e.g. `+0.35` or `−0.10`."""
    text = number(value, decimals)
    return text if text.startswith(MINUS) else f"+{text}"


def interval(low: float, high: float, *, sign: bool = False) -> str:
    """Format an interval as `[0.74, 0.88]` (or `[+0.07, +0.57]` with `sign`)."""
    show = signed if sign else number
    return f"[{show(low)}, {show(high)}]"


def min_successes(n: int, threshold: float) -> int | None:
    """The fewest successes out of `n` whose 95% Wilson lower bound reaches `threshold`.

    PLAN §7.2 asks the report to say this in plain language: on 20 episodes a lower bound of at least 0.40
    needs 13 successes.

    Args:
        n: Episodes in the suite.
        threshold: The lower-bound threshold.

    Returns:
        The count, or `None` if even `n` out of `n` does not reach it.

    Examples:
        >>> min_successes(20, 0.40)
        13
    """
    for successes in range(n + 1):
        if wilson_interval(successes, n).low >= threshold:
            return successes
    return None


def episodes_for_half_width(rate: float, n: int, target: float = TARGET_HALF_WIDTH) -> int | None:
    """How many episodes would bring the 95% Wilson interval to ±`target`, if the rate stayed the same.

    Args:
        rate: The observed success rate.
        n: Episodes run so far.
        target: The half-width to reach.

    Returns:
        `n` itself when the interval is already that narrow, the smallest larger episode count that gets
        there, or `None` if more than `MAX_EPISODES` would be needed.

    Examples:
        >>> episodes_for_half_width(0.5, 100)
        381
    """
    for episodes in range(n, MAX_EPISODES + 1):
        bounds = wilson_interval(round(rate * episodes), episodes)
        if (bounds.high - bounds.low) / 2 <= target:
            return episodes
    return None


def criterion_text(criterion: Criterion) -> str:
    """Describe a rubric criterion in one line, ids as Markdown code spans.

    Examples:
        >>> from benchtop_grade.models import MetricCriterion
        >>> criterion_text(MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.6))
        'Success lower bound on `nominal` ≥ 0.60'
    """
    if isinstance(criterion, MetricCriterion):
        suites = ", ".join(f"`{suite}`" for suite in criterion.suite_ids)
        if criterion.aggregate is not None and len(criterion.suite_ids) > 1:
            suites = f"{criterion.aggregate} over {suites}"
        group = f" per {criterion.group_by}" if criterion.group_by else ""
        if criterion.group_by and criterion.aggregate is not None and len(criterion.suite_ids) == 1:
            group += f" ({criterion.aggregate})"
        policy = f" for `{criterion.policy}`" if criterion.policy else ""
        if criterion.policies is not None:
            names = ", ".join(f"`{name}`" for name in criterion.policies)
            policy = f" for the {_POLICY_AGGREGATE[criterion.aggregate or 'mean']} {names}"
        metric = _METRIC_TEXT.get(criterion.metric, criterion.metric)
        return f"{metric}{group} on {suites}{policy} {_OPS[criterion.op]} {number(criterion.value)}"
    if isinstance(criterion, ArtifactCriterion):
        return f"Artifact `{criterion.artifact}` handed in"
    if isinstance(criterion, ReflectionCriterion):
        return f"Reflection `{criterion.reflection}`, at least {criterion.min_words:,} words"
    check: CheckCriterion = criterion
    return f"Check `{check.check}` {_OPS[check.op]} {check.value:g}"


def condition(row: SuiteRow) -> str:
    """The suite's condition in words, e.g. `exam · object mass 2` or `exam · out of distribution`."""
    parts = [row.split]
    if row.region != "in_distribution":
        parts.append(row.region.replace("_", " "))
    if row.perturbation:
        family, _, severity = row.perturbation.partition(":")
        parts.append(f"{family.replace('_', ' ')} {severity}")
    if row.instructions == "held_out":
        parts.append("held-out wording")
    return " · ".join(parts)
