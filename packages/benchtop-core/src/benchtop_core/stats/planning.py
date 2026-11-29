# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""How many episodes or successes a question needs: the planning side of the Wilson and Newcombe intervals.

`min_successes` is exact. The `episodes_*` helpers are planning estimates: they assume the observed rate stays
exactly the same as more episodes are run, which a fresh sample will not do, so treat their answer as the
least you should plan for, not a guarantee. They search with bisection, which is valid because every quantity
they test changes monotonically with the number of episodes (the property tests check this).
"""

import bisect
import math
from collections.abc import Callable

from benchtop_core.stats.intervals import (
    DEFAULT_CONFIDENCE,
    StatsInputError,
    _check_counts,
    newcombe_bounds,
    wilson_bounds,
    wilson_interval,
    z_value,
)

__all__ = [
    "MAX_PLANNED_EPISODES",
    "episodes_for_width",
    "episodes_to_clear",
    "episodes_to_separate",
    "min_successes",
]

MAX_PLANNED_EPISODES = 10_000_000
"""Default search limit of the `episodes_*` helpers; beyond it they answer `None` ("not practical")."""


def min_successes(trials: int, threshold: float, confidence: float = DEFAULT_CONFIDENCE) -> int | None:
    """Fewest successes out of `trials` episodes whose Wilson lower bound reaches `threshold`.

    The grader compares thresholds with the lower bound (ADR-006), so this answers "what does it take to
    pass".
    For example, a lower bound of at least 0.40 on 20 trials needs 13 successes (PLAN §7.2).

    Args:
        trials: Number of episodes that will be run.
        threshold: Required lower bound, in [0, 1].
        confidence: Coverage of the interval, strictly between 0 and 1.

    Returns:
        The smallest `k` with `wilson_interval(k, trials, confidence).low >= threshold`, or `None` if even
        `trials` successes out of `trials` fall short (or `trials` is 0).

    Raises:
        StatsInputError: If `trials` is negative or not a whole number, or `threshold` or `confidence` is
            invalid.
    """
    _, trials = _check_counts(0, trials)
    _check_fraction(threshold, "threshold")
    z_value(confidence)
    if trials == 0 or wilson_interval(trials, trials, confidence).low < threshold:
        return None
    return bisect.bisect_left(
        range(trials + 1), True, key=lambda k: wilson_interval(k, trials, confidence).low >= threshold
    )


def episodes_for_width(
    rate: float,
    width: float,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    max_episodes: int = MAX_PLANNED_EPISODES,
) -> int | None:
    """Episodes needed for the Wilson interval to be at most `width` wide, if the rate stays at `rate`.

    The report uses it to say how many more episodes would narrow a wide interval (PLAN §7.2).

    Args:
        rate: Expected success rate, in [0, 1] (usually the observed one).
        width: Target distance between the bounds, in (0, 1], e.g. 0.10 for 10 percentage points.
        confidence: Coverage of the interval, strictly between 0 and 1.
        max_episodes: Give up beyond this many episodes.

    Returns:
        The smallest episode count reaching the target, or `None` if more than `max_episodes` would be needed.

    Raises:
        StatsInputError: If an argument is outside its range.
    """
    _check_fraction(rate, "rate")
    _check_fraction(width, "width", allow_zero=False)
    z = z_value(confidence)

    def narrow_enough(trials: int) -> bool:
        low, high = wilson_bounds(rate, trials, z)
        return high - low <= width

    return _first_episode_count(narrow_enough, max_episodes)


def episodes_to_clear(
    rate: float,
    threshold: float,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    max_episodes: int = MAX_PLANNED_EPISODES,
) -> int | None:
    """Episodes needed for the Wilson lower bound to reach `threshold`, if the success rate stays at `rate`.

    Args:
        rate: Expected success rate, in [0, 1].
        threshold: Required lower bound, in [0, 1].
        confidence: Coverage of the interval, strictly between 0 and 1.
        max_episodes: Give up beyond this many episodes.

    Returns:
        The smallest episode count reaching the threshold, or `None` if `rate` does not exceed `threshold`
        (more episodes cannot lift the lower bound above the rate itself) or more than `max_episodes` would
        be needed.

    Raises:
        StatsInputError: If an argument is outside its range.
    """
    _check_fraction(rate, "rate")
    _check_fraction(threshold, "threshold")
    z = z_value(confidence)
    if threshold == 0.0:
        return 1
    if rate <= threshold:
        return None
    return _first_episode_count(lambda trials: wilson_bounds(rate, trials, z)[0] >= threshold, max_episodes)


def episodes_to_separate(
    rate_a: float,
    rate_b: float,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    max_episodes: int = MAX_PLANNED_EPISODES,
) -> int | None:
    """Episodes per policy for the Newcombe interval of A minus B to exclude zero, if both rates hold.

    Both policies are assumed to run the same number of episodes, as a comparison run does (PLAN §7.5).

    Args:
        rate_a: Expected success rate of policy A, in [0, 1].
        rate_b: Expected success rate of policy B, in [0, 1].
        confidence: Coverage of the interval, strictly between 0 and 1.
        max_episodes: Give up beyond this many episodes per policy.

    Returns:
        The smallest per-policy episode count that resolves the difference, or `None` if the rates are equal
        (there is no difference to resolve) or more than `max_episodes` would be needed.

    Raises:
        StatsInputError: If an argument is outside its range.
    """
    _check_fraction(rate_a, "rate_a")
    _check_fraction(rate_b, "rate_b")
    z = z_value(confidence)
    if rate_a == rate_b:
        return None

    def resolved(trials: int) -> bool:
        low, high = newcombe_bounds(rate_a, trials, rate_b, trials, z)
        return low > 0.0 or high < 0.0

    return _first_episode_count(resolved, max_episodes)


def _first_episode_count(reached: Callable[[int], bool], max_episodes: object) -> int | None:
    """Smallest `n` in [1, max_episodes] with `reached(n)`, for a predicate that stays true once it holds."""
    if isinstance(max_episodes, bool) or not isinstance(max_episodes, int) or max_episodes < 1:
        raise StatsInputError(
            f"max_episodes={max_episodes!r} is not a positive whole number.",
            cause="the search limit was given as zero, a negative number or a fraction.",
            fix="pass a positive integer such as max_episodes=100_000, or leave the default.",
        )
    low, high = 1, 1
    while not reached(high):
        if high >= max_episodes:
            return None
        low, high = high + 1, min(2 * high, max_episodes)
    return bisect.bisect_left(range(low, high + 1), True, key=reached) + low


def _check_fraction(value: object, name: str, *, allow_zero: bool = True) -> None:
    valid = (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(value)
        and (0.0 <= value <= 1.0 if allow_zero else 0.0 < value <= 1.0)
    )
    if not valid:
        interval = "[0, 1]" if allow_zero else "(0, 1]"
        raise StatsInputError(
            f"{name}={value!r} is not a fraction in {interval}.",
            cause="the value was given as a percentage (40 instead of 0.40) or is not a number.",
            fix=f"pass {name} as a fraction, for example {name}=0.40 for 40%.",
        )
