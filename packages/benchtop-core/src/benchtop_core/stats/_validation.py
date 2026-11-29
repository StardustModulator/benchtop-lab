# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Input checks shared by the statistics modules; every failure is a `StatsInputError` a learner can fix."""

import math
import numbers
import operator
from typing import SupportsIndex

from benchtop_core.errors import BenchtopError

MAX_TRIALS = 10**15
"""Largest episode count accepted; beyond it floating-point arithmetic stops being trustworthy."""


class StatsInputError(BenchtopError, ValueError):
    """Counts, rates or settings that no statistic can be computed from.

    It is a `ValueError`, so callers that already catch `ValueError` (which LeRobot's helpers raise) keep
    working.
    """


def check_counts(successes: object, trials: object, *, label: str = "the run") -> tuple[int, int]:
    """Return the counts as `int`s, or raise if they are not whole numbers with 0 <= successes <= trials."""
    n_success, n_trials = whole_number(successes), whole_number(trials)
    if n_success is None or n_trials is None:
        raise StatsInputError(
            f"The counts for {label} ({successes!r} successes, {trials!r} trials) are not whole numbers.",
            cause="a success rate or a list of episodes was passed where counts are expected.",
            fix="pass the number of successful episodes and the number of evaluated episodes as integers.",
        )
    if n_trials < 0 or n_success < 0 or n_success > n_trials:
        raise StatsInputError(
            f"{n_success} successes out of {n_trials} trials is impossible for {label}.",
            cause="the counts were swapped, are negative, or include episodes from another run.",
            fix="recount from the per-episode records: successes lie between 0 and the number of trials.",
        )
    if n_trials > MAX_TRIALS:
        raise StatsInputError(
            f"{n_trials:,} trials for {label} is more than the statistics support ({MAX_TRIALS:,}).",
            cause="the count is corrupted, for example a timestamp or a byte size was passed as a count.",
            fix="check where the count came from; real evaluations run hundreds or thousands of episodes.",
        )
    return n_success, n_trials


def check_whole(value: object, name: str, *, minimum: int) -> int:
    """Return `value` as an `int`, or raise if it is not a whole number of at least `minimum`."""
    number = whole_number(value)
    if number is None or number < minimum:
        raise StatsInputError(
            f"{name}={value!r} is not a whole number of at least {minimum}.",
            cause=f"{name} was given as a fraction, as text, or below {minimum}.",
            fix=f"pass an integer such as {name}=100_000, or leave the default.",
        )
    return number


def check_fraction(value: object, name: str, *, allow_zero: bool = True) -> float:
    """Return `value` as a `float`, or raise if it is not a finite number in [0, 1] (or (0, 1])."""
    number = _real(value)
    valid = number is not None and (0.0 <= number <= 1.0 if allow_zero else 0.0 < number <= 1.0)
    if number is None or not valid:
        interval = "[0, 1]" if allow_zero else "(0, 1]"
        raise StatsInputError(
            f"{name}={value!r} is not a fraction in {interval}.",
            cause="the value was given as a percentage (40 instead of 0.40), as text, or is not finite.",
            fix=f"pass {name} as a fraction, for example {name}=0.40 for 40%.",
        )
    return number


def check_confidence(value: object) -> float:
    """Return the confidence as a `float`, or raise if it is not a usable coverage strictly inside (0, 1)."""
    number = _real(value)
    if number is None or not 0.0 < number < 1.0 or 0.5 + number / 2.0 >= 1.0:
        raise StatsInputError(
            f"A confidence of {value!r} is not a usable coverage between 0 and 1.",
            cause="it was given as a percentage (95), as text, or so close to 1 that no interval exists.",
            fix="pass a fraction strictly between 0 and 1, for example confidence=0.95.",
        )
    return number


def whole_number(value: object) -> int | None:
    """`value` as an `int` if it is an integer other than `bool` (NumPy integers included), else `None`."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        return None
    return operator.index(value)


def _real(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
