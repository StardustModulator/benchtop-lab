# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Plain-language sentences that explain a success rate, a threshold check and a comparison of two policies.

Report cards, the CLI and the real-evaluation protocol all use these, so a result reads the same everywhere.
Each `Interpretation` also carries a machine-readable `verdict`, so a report can draw a status badge without
parsing the text.

Numbers are rounded so that what a reader sees never contradicts the verdict. A lower bound is always rounded
down; the threshold beside it is rounded down when the bound meets it and up when it does not, so the shown
bound is at or above the shown threshold exactly when the criterion is met. Rates that are compared in a
sentence get extra decimals until the comparison shows, and a difference that excludes zero never shows as 0.
Typography follows the docs style: a true minus sign (U+2212) and a no-break space before "percentage points".
"""

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from benchtop_core.stats._format import (
    MAX_DECIMALS,
    MINUS,
    NBSP,
    Rounding,
    exact_decimals,
    number,
    percent,
    round_percent,
)
from benchtop_core.stats._validation import StatsInputError, check_counts, check_fraction
from benchtop_core.stats.intervals import DEFAULT_CONFIDENCE, newcombe_interval, wilson_interval
from benchtop_core.stats.planning import (
    episodes_for_width,
    episodes_to_clear,
    episodes_to_separate,
    min_successes,
)

__all__ = [
    "DEFAULT_TARGET_WIDTH",
    "Interpretation",
    "Verdict",
    "describe_difference",
    "describe_success",
    "describe_threshold",
    "format_percent",
    "format_points",
]

DEFAULT_TARGET_WIDTH = 0.10
"""Interval width (10 percentage points) above which `describe_success` suggests running more episodes."""

_BASE_DECIMALS = 4
"""Threshold precision shown in text before rounding takes over (0.40383 is shown as 40.383%)."""

Verdict = Literal["no_data", "estimate", "meets", "below", "first_higher", "second_higher", "unresolved"]
"""Outcome of an interpretation: `describe_success` gives `estimate`; `describe_threshold` gives `meets` or
`below`; `describe_difference` gives `first_higher`, `second_higher` or `unresolved`; all give `no_data` when
there are no episodes."""


@dataclass(frozen=True, slots=True)
class Interpretation:
    """A verdict, a sentence that states it, and the sentences that explain it.

    Attributes:
        verdict: Machine-readable outcome, for badges and filters (see `Verdict`).
        headline: One sentence that stands on its own (a report card shows it in bold).
        details: Supporting sentences, in reading order.
    """

    verdict: Verdict
    headline: str
    details: tuple[str, ...] = ()

    def __str__(self) -> str:
        return " ".join((self.headline, *self.details))


def format_percent(value: float, *, decimals: int = 0, rounding: Rounding = "nearest") -> str:
    """Format a proportion as a percentage, e.g. `0.853` as `"85%"`.

    Args:
        value: A proportion (1.0 is 100%). Negative values get a true minus sign.
        decimals: Digits after the decimal point.
        rounding: `"nearest"` (halves away from zero), or `"down"`/`"up"` (towards minus/plus infinity).

    Returns:
        The formatted percentage, or `"n/a"` for `nan`.

    Example:
        >>> format_percent(0.425, decimals=1), format_percent(0.3999, rounding="down")
        ('42.5%', '39%')
    """
    if math.isnan(value):
        return "n/a"
    return f"{number(round_percent(value, decimals, rounding), decimals)}%"


def format_points(difference: float, *, decimals: int = 0) -> str:
    """Format a difference of two rates in percentage points with an explicit sign, e.g. `"+20"`.

    A difference that is not exactly zero is never shown as zero: more decimals are used (up to 3), and a
    difference still smaller than that is shown as the smallest visible step in its direction (`+0.001`).

    Args:
        difference: Difference of two proportions (0.2 is 20 points).
        decimals: Minimum digits after the decimal point.

    Returns:
        The signed number without the unit, or `"n/a"` for `nan`.
    """
    if math.isnan(difference):
        return "n/a"
    exact = percent(difference)
    shown = round_percent(difference, decimals)
    while shown.is_zero() and not exact.is_zero() and decimals < 3:  # noqa: PLR2004 (3 decimals of a point)
        decimals += 1
        shown = round_percent(difference, decimals)
    if shown.is_zero() and not exact.is_zero():
        shown = Decimal(1).scaleb(-decimals).copy_sign(exact)
    return number(shown, decimals, plus=True)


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
        Verdict `estimate` (or `no_data`). For 17 of 20 the headline is "17 of 20 episodes succeeded (85%).",
        followed by the interval, its width, and the episode count that would narrow it to 10 points.

    Raises:
        StatsInputError: If the counts or settings are invalid.
    """
    successes, trials = check_counts(successes, trials)
    target_width = check_fraction(target_width, "target_width", allow_zero=False)
    interval = wilson_interval(successes, trials, confidence)
    if trials == 0:
        return Interpretation(
            "no_data",
            "No episodes were run, so there is no success rate to report.",
            ("Run the suite again; a success rate needs at least one finished episode.",),
        )
    rate = successes / trials
    wide = interval.width > target_width
    target = percent(target_width)
    decimals = 0
    while True:  # Show the width with enough decimals that it reads as above or within the target, as it is.
        low, high = (round_percent(bound, decimals) for bound in (interval.low, interval.high))
        if (high - low > target) == wide or decimals == MAX_DECIMALS:
            break
        decimals += 1
    target_text = number(target, exact_decimals(target_width))
    details = [
        f"With {_level(confidence)} confidence the true success rate is between {number(low, decimals)}% and"
        f" {number(high, decimals)}%.",
        f"The interval spans {number(high - low, decimals)}{NBSP}percentage points.",
    ]
    if wide:
        needed = episodes_for_width(rate, target_width, confidence)
        if needed is not None:
            details.append(
                f"If the rate held at {format_percent(rate)}, about {needed:,} episodes in total"
                f" ({needed - trials:,} more) would narrow it to {target_text}{NBSP}percentage points."
            )
    else:
        details.append(f"That is within the {target_text}-point target width.")
    return Interpretation(
        "estimate",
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
        Verdict `meets`, `below` or `no_data`; a headline that starts with "Meets the criterion" or "Does not
        meet the criterion yet"; the reason the lower bound is used; and what it would take to pass.

    Raises:
        StatsInputError: If the counts or settings are invalid.
    """
    successes, trials = check_counts(successes, trials)
    threshold = check_fraction(threshold, "threshold")
    interval = wilson_interval(successes, trials, confidence)
    level = _level(confidence)
    decimals = min(exact_decimals(threshold), _BASE_DECIMALS)
    if trials == 0:
        required = format_percent(threshold, decimals=decimals, rounding="up")
        return Interpretation(
            "no_data",
            "No episodes were run, so the criterion cannot be checked.",
            (f"Run the suite; the criterion needs a lower bound of at least {required}.",),
        )
    rate = successes / trials
    meets = interval.low >= threshold
    shown_low = format_percent(interval.low, decimals=decimals, rounding="down")
    required = format_percent(threshold, decimals=decimals, rounding="down" if meets else "up")
    if meets:
        headline = (
            f"Meets the criterion: the lower bound of the {level} interval is {shown_low},"
            f" at or above the required {required}."
        )
    else:
        headline = (
            f"Does not meet the criterion yet: the lower bound of the {level} interval is {shown_low},"
            f" below the required {required}."
        )
    rate_text, rate_required = _rate_beside(rate, threshold, decimals)
    details = [
        f"The criterion uses the lower bound rather than the observed rate ({rate_text}),"
        " so a lucky streak cannot pass."
    ]
    needed = min_successes(trials, threshold, confidence)
    if needed is None:
        perfect = episodes_to_clear(1.0, threshold, confidence)
        tail = f"; it takes at least {_episodes(perfect)}" if perfect is not None else ""
        details.append(f"With only {_episodes(trials)} even a perfect record cannot reach {required}{tail}.")
    elif needed > 0:
        details.append(
            f"With {_episodes(trials)}, a lower bound of at least {required} needs"
            f" at least {needed:,} successes."
        )
    if not meets:
        if rate <= threshold:
            relation = "equal to" if rate == threshold else "below"
            details.append(
                f"The observed rate is itself {relation} {rate_required}, so more episodes alone will not"
                " lift the lower bound to it; the policy needs to improve."
            )
        elif rate < 1.0:
            planned = episodes_to_clear(rate, threshold, confidence)
            if planned is not None:
                details.append(
                    f"If the rate held at {rate_text}, about {planned:,} episodes in total would lift the"
                    f" lower bound to {rate_required}; new episodes vary, so plan for more."
                )
    return Interpretation("meets" if meets else "below", headline, tuple(details))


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
        Verdict `first_higher`, `second_higher`, `unresolved` or `no_data`; the verdict sentence; the two
        observed rates; and, when unresolved, what it would take to resolve the difference.

    Raises:
        StatsInputError: If the counts, settings or labels are invalid.
    """
    successes_a, trials_a = check_counts(successes_a, trials_a, label="policy A")
    successes_b, trials_b = check_counts(successes_b, trials_b, label="policy B")
    name_a, name_b = _labels(labels)
    interval = newcombe_interval(successes_a, trials_a, successes_b, trials_b, confidence)
    if trials_a == 0 or trials_b == 0:
        missing = name_a if trials_a == 0 else name_b
        return Interpretation(
            "no_data",
            f"{missing} has no finished episodes, so {name_a} and {name_b} cannot be compared.",
            ("Grade both policies on the same suites and seeds, then compare again.",),
        )
    rate_a, rate_b = successes_a / trials_a, successes_b / trials_b
    difference = format_points(rate_a - rate_b)
    bounds = f"{format_points(interval.low)} to {format_points(interval.high)}"
    level = _level(confidence)
    gap = f"{name_a} {MINUS} {name_b}"
    verdict: Verdict
    if interval.excludes_zero():
        verdict = "first_higher" if interval.low > 0.0 else "second_higher"
        better = name_a if verdict == "first_higher" else name_b
        headline = (
            f"{better} has the higher success rate: {gap} is {difference}{NBSP}percentage points"
            f" ({level} interval {bounds}), and the interval excludes zero."
        )
    else:
        verdict = "unresolved"
        headline = (
            f"These episodes cannot tell {name_a} and {name_b} apart: {gap} is"
            f" {difference}{NBSP}percentage points, but the {level} interval ({bounds}) includes zero."
        )
    shown_a, shown_b = _distinct(rate_a, rate_b)
    details = [
        f"{name_a} succeeded in {successes_a:,} of {_episodes(trials_a)} ({shown_a}),"
        f" {name_b} in {successes_b:,} of {trials_b:,} ({shown_b})."
    ]
    if verdict == "unresolved":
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
                f"If the rates held at {shown_a} and {shown_b}, about {planned:,} episodes per policy would"
                " resolve a difference this size."
            )
    return Interpretation(verdict, headline, tuple(details))


def _rate_beside(rate: float, threshold: float, decimals: int) -> tuple[str, str]:
    """The rate and the threshold as shown side by side, ordered the way the true values are."""
    if rate < threshold:  # Rounding the rate down and the threshold up keeps it visibly below.
        return (
            format_percent(rate, decimals=decimals, rounding="down"),
            format_percent(threshold, decimals=decimals, rounding="up"),
        )
    if rate == threshold:
        same = format_percent(threshold, decimals=decimals, rounding="up")
        return same, same
    while decimals < MAX_DECIMALS and round_percent(rate, decimals) <= round_percent(
        threshold, decimals, "up"
    ):
        decimals += 1
    return (
        format_percent(rate, decimals=decimals),
        format_percent(threshold, decimals=decimals, rounding="up"),
    )


def _distinct(rate_a: float, rate_b: float) -> tuple[str, str]:
    """Two rates with enough decimals that different rates never look the same."""
    decimals = 0
    while (
        rate_a != rate_b
        and decimals < MAX_DECIMALS
        and round_percent(rate_a, decimals) == round_percent(rate_b, decimals)
    ):
        decimals += 1
    return format_percent(rate_a, decimals=decimals), format_percent(rate_b, decimals=decimals)


def _labels(labels: object) -> tuple[str, str]:
    items = list(labels) if isinstance(labels, tuple | list) else []
    names = [item.strip() for item in items if isinstance(item, str)]
    match names:
        case [first, second] if len(items) == len(names) and first and second and first != second:
            return first, second
        case _:
            raise StatsInputError(
                f"The policy labels {labels!r} cannot tell the two policies apart.",
                cause="there are not exactly two labels, a label is empty, or both have the same name.",
                fix="pass two distinct, non-empty names, for example labels=('ACT', 'MLP').",
            )


def _level(confidence: float) -> str:
    return format_percent(confidence, decimals=exact_decimals(confidence))


def _episodes(count: int) -> str:
    return f"{count:,} episode" if count == 1 else f"{count:,} episodes"
