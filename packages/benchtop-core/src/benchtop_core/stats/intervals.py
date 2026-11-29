# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Wilson score interval for a success rate and Newcombe's interval for a difference of two rates.

Both are computed with the standard library only. They describe evaluation sampling noise (which episodes
happened to be drawn), not the variation between training runs of the same recipe.
"""

import math
import operator
from dataclasses import dataclass
from statistics import NormalDist
from typing import SupportsIndex

from benchtop_core.errors import BenchtopError

__all__ = [
    "DEFAULT_CONFIDENCE",
    "Interval",
    "StatsInputError",
    "newcombe_interval",
    "wilson_interval",
    "z_value",
]

DEFAULT_CONFIDENCE = 0.95
"""Coverage used everywhere unless a criterion says otherwise (PLAN §7.2)."""


class StatsInputError(BenchtopError, ValueError):
    """Counts, rates or settings that no statistic can be computed from.

    It is a `ValueError`, so callers that already catch `ValueError` (which LeRobot's helpers raise) keep
    working.
    """


@dataclass(frozen=True, slots=True)
class Interval:
    """A two-sided confidence interval.

    Attributes:
        low: Lower bound. For a success rate it lies in [0, 1]; for a difference of rates in [-1, 1].
        high: Upper bound.
        confidence: Coverage of the interval, strictly between 0 and 1 (0.95 for a 95% interval).
    """

    low: float
    high: float
    confidence: float

    @property
    def defined(self) -> bool:
        """Whether the interval has bounds. It has none (both `nan`) when there were no episodes."""
        return not (math.isnan(self.low) or math.isnan(self.high))

    @property
    def width(self) -> float:
        """Distance between the bounds (`nan` when the interval is undefined)."""
        return self.high - self.low

    def contains(self, value: float) -> bool:
        """Whether `value` lies inside the interval, bounds included. Always false when undefined."""
        return self.low <= value <= self.high

    def excludes_zero(self) -> bool:
        """Whether zero lies strictly outside the interval: the test for a real difference of two rates."""
        return self.low > 0.0 or self.high < 0.0


def z_value(confidence: float = DEFAULT_CONFIDENCE) -> float:
    """Two-sided standard normal quantile for a coverage, e.g. 1.959964 for 0.95.

    Args:
        confidence: Coverage strictly between 0 and 1.

    Returns:
        The `z` with P(-z < Z < z) = `confidence` for a standard normal Z.

    Raises:
        StatsInputError: If `confidence` is not a number strictly between 0 and 1.
    """
    _check_confidence(confidence)
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson_interval(successes: int, trials: int, confidence: float = DEFAULT_CONFIDENCE) -> Interval:
    """Wilson score interval (no continuity correction) for `successes` out of `trials` episodes.

    The same method as `lerobot.utils.eval_stats.wilson_interval`, which `lerobot-eval` reports. The results
    agree to within 1e-15; the one deliberate difference is that the bounds are exactly 0 when nothing
    succeeded and exactly 1 when everything did, where LeRobot's floating-point arithmetic leaves values like
    3e-17.

    Args:
        successes: Number of successful episodes.
        trials: Number of evaluated episodes.
        confidence: Coverage strictly between 0 and 1.

    Returns:
        The interval as proportions in [0, 1]. With 0 trials both bounds are `nan` (as in LeRobot) and
        `Interval.defined` is false.

    Raises:
        StatsInputError: If the counts are not whole numbers, are negative, or `successes > trials`, or if
            `confidence` is outside (0, 1).

    Example:
        >>> interval = wilson_interval(9, 10)
        >>> round(interval.low, 3), round(interval.high, 3)
        (0.596, 0.982)
    """
    successes, trials = _check_counts(successes, trials)
    z = z_value(confidence)
    if trials == 0:
        return Interval(math.nan, math.nan, confidence)
    low, high = wilson_bounds(successes / trials, trials, z)
    return Interval(low, high, confidence)


def newcombe_interval(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> Interval:
    """Newcombe's hybrid score interval for the difference of two independent success rates, A minus B.

    Method 10 of Newcombe (1998), "Interval estimation for the difference between independent proportions:
    comparison of eleven methods", Statistics in Medicine 17: 873-890. It combines the two Wilson intervals,
    so it stays inside [-1, 1] and behaves well with few episodes and rates near 0 or 1. A difference is
    resolved only when the interval excludes zero (`Interval.excludes_zero`); two overlapping Wilson intervals
    do not show that the rates are equal, and the Newcombe interval can exclude zero even when they overlap.

    Args:
        successes_a: Successful episodes of policy A.
        trials_a: Evaluated episodes of policy A.
        successes_b: Successful episodes of policy B.
        trials_b: Evaluated episodes of policy B.
        confidence: Coverage strictly between 0 and 1.

    Returns:
        The interval for rate(A) - rate(B), in [-1, 1]. Both bounds are `nan` if either policy has 0 trials.

    Raises:
        StatsInputError: If either pair of counts is impossible or `confidence` is outside (0, 1).

    Example:
        >>> interval = newcombe_interval(56, 70, 48, 80)
        >>> round(interval.low, 4), round(interval.high, 4)
        (0.0524, 0.3339)
    """
    successes_a, trials_a = _check_counts(successes_a, trials_a, label="policy A")
    successes_b, trials_b = _check_counts(successes_b, trials_b, label="policy B")
    z = z_value(confidence)
    if trials_a == 0 or trials_b == 0:
        return Interval(math.nan, math.nan, confidence)
    low, high = newcombe_bounds(successes_a / trials_a, trials_a, successes_b / trials_b, trials_b, z)
    return Interval(low, high, confidence)


def wilson_bounds(rate: float, trials: float, z: float) -> tuple[float, float]:
    """Wilson bounds for an observed `rate` over `trials` episodes, for any real rate and positive count.

    The counting wrapper is `wilson_interval`; this form also serves planning questions such as "how wide
    would the interval be after 300 episodes at the same rate". Inputs are not validated.
    """
    z2 = z * z
    denominator = 1.0 + z2 / trials
    centre = (rate + z2 / (2.0 * trials)) / denominator
    half_width = z * math.sqrt(rate * (1.0 - rate) / trials + z2 / (4.0 * trials * trials)) / denominator
    low = 0.0 if rate <= 0.0 else max(0.0, centre - half_width)
    high = 1.0 if rate >= 1.0 else min(1.0, centre + half_width)
    return low, high


def newcombe_bounds(
    rate_a: float, trials_a: float, rate_b: float, trials_b: float, z: float
) -> tuple[float, float]:
    """Newcombe bounds for observed rates and positive trial counts (counting form: `newcombe_interval`)."""
    low_a, high_a = wilson_bounds(rate_a, trials_a, z)
    low_b, high_b = wilson_bounds(rate_b, trials_b, z)
    difference = rate_a - rate_b
    low = difference - math.hypot(rate_a - low_a, high_b - rate_b)
    high = difference + math.hypot(high_a - rate_a, rate_b - low_b)
    return max(-1.0, low), min(1.0, high)


def _check_confidence(confidence: object) -> None:
    if isinstance(confidence, bool) or not isinstance(confidence, int | float) or not 0.0 < confidence < 1.0:
        raise StatsInputError(
            f"A confidence of {confidence!r} is not a coverage between 0 and 1.",
            cause="the value was given as a percentage (95) or as text instead of a fraction.",
            fix="pass a fraction strictly between 0 and 1, for example confidence=0.95.",
        )


def _check_counts(successes: object, trials: object, *, label: str = "the run") -> tuple[int, int]:
    whole = tuple(_whole_number(value) for value in (successes, trials))
    if whole[0] is None or whole[1] is None:
        raise StatsInputError(
            f"The counts for {label} ({successes!r} successes, {trials!r} trials) are not whole numbers.",
            cause="a success rate or a list of episodes was passed where counts are expected.",
            fix="pass the number of successful episodes and the number of evaluated episodes as integers.",
        )
    n_success, n_trials = whole[0], whole[1]
    if n_trials < 0 or n_success < 0 or n_success > n_trials:
        raise StatsInputError(
            f"{n_success} successes out of {n_trials} trials is impossible for {label}.",
            cause="the counts were swapped, are negative, or include episodes from another run.",
            fix="recount from the per-episode records: successes lie between 0 and the number of trials.",
        )
    return n_success, n_trials


def _whole_number(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        return None
    return operator.index(value)
