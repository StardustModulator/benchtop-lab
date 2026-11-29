# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Plain-language sentences that explain a success rate, a threshold check and a comparison of two policies.

Report cards, the CLI and the real-evaluation protocol all use these, so a result reads the same everywhere.
Numbers are rounded so that what a reader sees never contradicts the verdict: a lower bound shown next to a
threshold is rounded down at the threshold's precision, and a difference that excludes zero never shows as 0.
Typography follows the docs style: a true minus sign (U+2212) and a no-break space before "percentage points".
"""

import math
from dataclasses import dataclass
from typing import Literal

from benchtop_core.stats.intervals import (
    DEFAULT_CONFIDENCE,
    StatsInputError,
    _check_counts,
    newcombe_interval,
    wilson_interval,
)
from benchtop_core.stats.planning import (
    _check_fraction,
    episodes_for_width,
    episodes_to_clear,
    episodes_to_separate,
    min_successes,
)

__all__ = [
    "DEFAULT_TARGET_WIDTH",
    "Interpretation",
    "describe_difference",
    "describe_success",
    "describe_threshold",
    "format_percent",
    "format_points",
]

DEFAULT_TARGET_WIDTH = 0.10
"""Interval width (10 percentage points) above which `describe_success` suggests running more episodes."""

_MAX_POINT_DECIMALS = 3
_EXACT = 1e-9
MINUS = "\N{MINUS SIGN}"
NBSP = "\N{NO-BREAK SPACE}"
Rounding = Literal["nearest", "down", "up"]


@dataclass(frozen=True, slots=True)
class Interpretation:
    """A verdict sentence and the sentences that explain it.

    Attributes:
        headline: One sentence that stands on its own (a report card shows it in bold).
        details: Supporting sentences, in reading order.
    """

    headline: str
    details: tuple[str, ...] = ()

    def __str__(self) -> str:
        return " ".join((self.headline, *self.details))


def format_percent(value: float, *, decimals: int = 0, rounding: Rounding = "nearest") -> str:
    """Format a proportion as a percentage, e.g. `0.853` as `"85%"`.

    Args:
        value: A proportion (1.0 is 100%). Negative values get a true minus sign.
        decimals: Digits after the decimal point.
        rounding: `"nearest"`, or `"down"`/`"up"` to round towards minus/plus infinity (used for bounds that
            are compared with a threshold).

    Returns:
        The formatted percentage, or `"n/a"` for `nan`.
    """
    if math.isnan(value):
        return "n/a"
    return f"{_signed(_round(100.0 * value, decimals, rounding), decimals)}%"


def format_points(difference: float, *, decimals: int = 0) -> str:
    """Format a difference of two rates in percentage points with an explicit sign, e.g. `"+20"`.

    A difference that is not exactly zero is never shown as zero: more decimals are used (up to 3) until the
    rounded value is non-zero, so its sign stays visible.

    Args:
        difference: Difference of two proportions (0.2 is 20 points).
        decimals: Minimum digits after the decimal point.

    Returns:
        The signed number without the unit, or `"n/a"` for `nan`.
    """
    if math.isnan(difference):
        return "n/a"
    points = 100.0 * difference
    while decimals < _MAX_POINT_DECIMALS and points != 0.0 and round(points, decimals) == 0.0:
        decimals += 1
    rounded = round(points, decimals)
    if rounded == 0.0 and points != 0.0:
        rounded = math.copysign(10.0**-decimals, points)
    return _signed(rounded, decimals, plus=True)


def describe_success(
    successes: int,
    trials: int,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    target_width: float = DEFAULT_TARGET_WIDTH,
) -> Interpretation:
    """Explain a success count: the rate, its interval, and how many episodes would narrow a wide interval.

    Args:
        successes: Successful episodes.
        trials: Evaluated episodes.
        confidence: Coverage of the interval.
        target_width: Interval width above which the text suggests how many episodes would reach it.

    Returns:
        For 17 of 20: "17 of 20 episodes succeeded (85%)." then "With 95% confidence the true success rate is
        between 64% and 95%.", the width, and the episode count that would narrow it to 10 points.

    Raises:
        StatsInputError: If the counts or settings are invalid.
    """
    successes, trials = _check_counts(successes, trials)
    _check_fraction(target_width, "target_width", allow_zero=False)
    interval = wilson_interval(successes, trials, confidence)
    if trials == 0:
        return Interpretation(
            "No episodes were run, so there is no success rate to report.",
            ("Run the suite again; a success rate needs at least one finished episode.",),
        )
    rate = successes / trials
    low, high = (format_percent(bound) for bound in (interval.low, interval.high))
    shown_width = round(100.0 * interval.high) - round(100.0 * interval.low)
    details = [
        f"With {_confidence(confidence)} confidence the true success rate is between {low} and {high}.",
        f"The interval spans {shown_width}{NBSP}percentage points.",
    ]
    target = format_percent(target_width, decimals=_decimals_for(target_width)).removesuffix("%")
    if interval.width > target_width:
        needed = episodes_for_width(rate, target_width, confidence)
        if needed is not None:
            details.append(
                f"If the rate held at {format_percent(rate)}, about {needed:,} episodes in total"
                f" ({needed - trials:,} more) would narrow it to {target}{NBSP}percentage points."
            )
    else:
        details.append(f"That is within the {target}-point target width.")
    return Interpretation(
        f"{successes:,} of {_episodes(trials)} succeeded ({format_percent(rate)}).",
        tuple(details),
    )


def describe_threshold(
    successes: int,
    trials: int,
    threshold: float,
    confidence: float = DEFAULT_CONFIDENCE,
) -> Interpretation:
    """Explain whether a success count meets a criterion on the Wilson lower bound (ADR-006).

    Args:
        successes: Successful episodes.
        trials: Evaluated episodes.
        threshold: Required lower bound, in [0, 1].
        confidence: Coverage of the interval.

    Returns:
        A headline that starts with "Meets the criterion" or "Does not meet the criterion yet", the reason the
        lower bound is used, and what it would take to pass.

    Raises:
        StatsInputError: If the counts or settings are invalid.
    """
    successes, trials = _check_counts(successes, trials)
    _check_fraction(threshold, "threshold")
    interval = wilson_interval(successes, trials, confidence)
    level = _confidence(confidence)
    decimals = _decimals_for(threshold)
    required = format_percent(threshold, decimals=decimals, rounding="up")
    if trials == 0:
        return Interpretation(
            "No episodes were run, so the criterion cannot be checked.",
            (f"Run the suite; the criterion needs a lower bound of at least {required}.",),
        )
    rate = successes / trials
    shown_low = format_percent(interval.low, decimals=decimals, rounding="down")
    if interval.low >= threshold:
        headline = (
            f"Meets the criterion: the lower bound of the {level} interval is {shown_low},"
            f" at or above the required {required}."
        )
    else:
        headline = (
            f"Does not meet the criterion yet: the lower bound of the {level} interval is {shown_low},"
            f" below the required {required}."
        )
    details = [
        f"The criterion uses the lower bound rather than the observed rate ({format_percent(rate)}),"
        " so a lucky run of a few episodes cannot pass."
    ]
    needed = min_successes(trials, threshold, confidence)
    if needed is not None:
        details.append(
            f"With {_episodes(trials)}, a lower bound of at least {required} needs"
            f" at least {needed:,} successes."
        )
    else:
        perfect = episodes_to_clear(1.0, threshold, confidence)
        tail = f"; it takes at least {_episodes(perfect)}" if perfect is not None else ""
        details.append(f"With only {_episodes(trials)} even a perfect record cannot reach {required}{tail}.")
    if interval.low < threshold:
        if rate <= threshold:
            relation = "equal to" if rate == threshold else "below"
            details.append(
                f"The observed rate is itself {relation} {required}, so more episodes alone will not lift the"
                " lower bound to it; the policy needs to improve."
            )
        elif rate < 1.0:
            planned = episodes_to_clear(rate, threshold, confidence)
            if planned is not None:
                details.append(
                    f"If the rate held at {format_percent(rate)}, about {planned:,} episodes in total would"
                    f" lift the lower bound to {required}; new episodes vary, so plan for more."
                )
    return Interpretation(headline, tuple(details))


def describe_difference(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    labels: tuple[str, str] = ("A", "B"),
) -> Interpretation:
    """Explain the difference between two policies' success rates with the Newcombe interval (PLAN §7.5).

    The headline names a better policy only when the interval for the difference excludes zero.

    Args:
        successes_a: Successful episodes of the first policy.
        trials_a: Evaluated episodes of the first policy.
        successes_b: Successful episodes of the second policy.
        trials_b: Evaluated episodes of the second policy.
        confidence: Coverage of the interval.
        labels: Names of the two policies as they should appear in the text.

    Returns:
        The verdict, the two observed rates and, when unresolved, what it would take to resolve the
        difference.

    Raises:
        StatsInputError: If the counts, settings or labels are invalid.
    """
    successes_a, trials_a = _check_counts(successes_a, trials_a, label="policy A")
    successes_b, trials_b = _check_counts(successes_b, trials_b, label="policy B")
    name_a, name_b = (label.strip() for label in labels)
    if not name_a or not name_b or name_a == name_b:
        raise StatsInputError(
            f"The policy labels {labels!r} cannot tell the two policies apart.",
            cause="a label is empty or both policies have the same name.",
            fix="pass two distinct, non-empty names, for example labels=('ACT', 'MLP').",
        )
    interval = newcombe_interval(successes_a, trials_a, successes_b, trials_b, confidence)
    if trials_a == 0 or trials_b == 0:
        missing = name_a if trials_a == 0 else name_b
        return Interpretation(
            f"{missing} has no finished episodes, so {name_a} and {name_b} cannot be compared.",
            ("Grade both policies on the same suites and seeds, then compare again.",),
        )
    rate_a, rate_b = successes_a / trials_a, successes_b / trials_b
    difference = format_points(rate_a - rate_b)
    bounds = f"{format_points(interval.low)} to {format_points(interval.high)}"
    level = _confidence(confidence)
    gap = f"{name_a} {MINUS} {name_b}"
    if interval.excludes_zero():
        better = name_a if interval.low > 0.0 else name_b
        headline = (
            f"{better} has the higher success rate: {gap} is {difference}{NBSP}percentage points"
            f" ({level} interval {bounds}), and the interval excludes zero."
        )
    else:
        headline = (
            f"These episodes cannot tell {name_a} and {name_b} apart: {gap} is"
            f" {difference}{NBSP}percentage points, but the {level} interval ({bounds}) includes zero."
        )
    details = [
        f"{name_a} succeeded in {successes_a:,} of {_episodes(trials_a)} ({format_percent(rate_a)}),"
        f" {name_b} in {successes_b:,} of {trials_b:,} ({format_percent(rate_b)})."
    ]
    if not interval.excludes_zero():
        details.append(
            "An interval that includes zero is not evidence that the two are equal; the difference is too"
            " small to resolve with this many episodes."
        )
        planned = episodes_to_separate(rate_a, rate_b, confidence)
        if rate_a == rate_b:
            details.append(
                "The observed rates are identical, so more episodes would only narrow the interval."
            )
        elif planned is not None:
            details.append(
                f"If the rates held at {format_percent(rate_a)} and {format_percent(rate_b)}, about"
                f" {planned:,} episodes per policy would resolve a difference this size."
            )
    return Interpretation(headline, tuple(details))


def _round(value: float, decimals: int, rounding: Rounding) -> float:
    if rounding == "nearest":
        return round(value, decimals)
    scale = 10.0**decimals
    # The tolerance stops binary noise (28.999999999999996 for 0.29) from rounding a whole value away.
    if rounding == "down":
        return math.floor(value * scale + 1e-9) / scale
    return math.ceil(value * scale - 1e-9) / scale


def _signed(value: float, decimals: int, *, plus: bool = False) -> str:
    text = f"{abs(value):,.{decimals}f}"
    if value < 0.0 and float(text.replace(",", "")) != 0.0:
        return f"{MINUS}{text}"
    if plus and value > 0.0:
        return f"+{text}"
    return text


def _decimals_for(fraction: float) -> int:
    """Fewest decimals (up to 4) that show `fraction` exactly as a percentage: 0.4 → 0, 0.425 → 1."""
    percent = 100.0 * fraction
    return next((d for d in range(4) if abs(round(percent, d) - percent) < _EXACT), 4)


def _confidence(confidence: float) -> str:
    return format_percent(confidence, decimals=_decimals_for(confidence))


def _episodes(count: int) -> str:
    return f"{count:,} episode" if count == 1 else f"{count:,} episodes"
