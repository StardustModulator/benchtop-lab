# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Wilson and Newcombe intervals match published reference values and LeRobot's own Wilson helper."""

import math

import numpy as np
import pytest
from lerobot.utils.eval_stats import wilson_interval as lerobot_wilson

from benchtop_core.errors import BenchtopError
from benchtop_core.stats import (
    Interval,
    StatsInputError,
    newcombe_interval,
    wilson_interval,
    z_value,
)

# Newcombe RG (1998a). Two-sided confidence intervals for the single proportion: comparison of seven methods.
# Statistics in Medicine 17: 857-872. Table I, method 3 (Wilson score interval without continuity correction).
NEWCOMBE_1998A_WILSON = [
    ((81, 263), (0.2553, 0.3662)),
    ((15, 148), (0.0624, 0.1605)),
    ((0, 20), (0.0000, 0.1611)),
    ((1, 29), (0.0061, 0.1718)),
]

# Newcombe RG (1998b). Interval estimation for the difference between independent proportions: comparison of
# eleven methods. Statistics in Medicine 17: 873-890. Table II, method 10 (hybrid score, no continuity
# correction).
NEWCOMBE_1998B_DIFFERENCE = [
    ((56, 70, 48, 80), (0.0524, 0.3339)),
    ((9, 10, 3, 10), (0.1705, 0.8090)),
    ((6, 7, 2, 7), (0.0582, 0.8062)),
    ((5, 56, 0, 29), (-0.0381, 0.1926)),
    ((0, 10, 0, 20), (-0.1611, 0.2775)),
    ((0, 10, 0, 10), (-0.2775, 0.2775)),
    ((10, 10, 0, 20), (0.6791, 1.0000)),
    ((10, 10, 0, 10), (0.6075, 1.0000)),
]


@pytest.mark.parametrize(("counts", "expected"), NEWCOMBE_1998A_WILSON)
def test_wilson_matches_newcombe_1998_table_1(counts: tuple[int, int], expected: tuple[float, float]) -> None:
    interval = wilson_interval(*counts)
    assert (round(interval.low, 4), round(interval.high, 4)) == expected


@pytest.mark.parametrize(("counts", "expected"), NEWCOMBE_1998B_DIFFERENCE)
def test_newcombe_matches_newcombe_1998_table_2(
    counts: tuple[int, int, int, int], expected: tuple[float, float]
) -> None:
    interval = newcombe_interval(*counts)
    assert (round(interval.low, 4), round(interval.high, 4)) == expected


def test_wilson_matches_the_worked_example_in_the_docs() -> None:
    interval = wilson_interval(7, 10)
    assert (round(interval.low, 3), round(interval.high, 3)) == (0.397, 0.892)


@pytest.mark.parametrize("confidence", [0.5, 0.8, 0.9, 0.95, 0.99, 0.999])
def test_wilson_agrees_with_lerobot_for_every_count_up_to_120_trials(confidence: float) -> None:
    for trials in range(1, 121):
        for successes in range(trials + 1):
            ours = wilson_interval(successes, trials, confidence)
            theirs = lerobot_wilson(successes, trials, confidence)
            assert ours.low == pytest.approx(theirs[0], abs=1e-15), (successes, trials)
            assert ours.high == pytest.approx(theirs[1], abs=1e-15), (successes, trials)


@pytest.mark.parametrize(("successes", "trials"), [(0, 1), (13, 20), (500, 1000), (99_999, 100_000)])
def test_wilson_agrees_with_lerobot_for_large_and_lopsided_counts(successes: int, trials: int) -> None:
    theirs = lerobot_wilson(successes, trials)
    ours = wilson_interval(successes, trials)
    assert (ours.low, ours.high) == pytest.approx(theirs, abs=1e-15)


def test_wilson_and_lerobot_both_give_nan_for_no_trials() -> None:
    interval = wilson_interval(0, 0)
    assert math.isnan(interval.low)
    assert math.isnan(interval.high)
    assert all(math.isnan(bound) for bound in lerobot_wilson(0, 0))
    assert not interval.defined
    assert math.isnan(interval.width)
    assert not interval.contains(0.5)


def test_wilson_bounds_are_exact_at_zero_and_all_successes() -> None:
    assert wilson_interval(0, 10).low == 0.0
    assert wilson_interval(10, 10).high == 1.0
    assert wilson_interval(0, 1).low == 0.0
    assert wilson_interval(1, 1).high == 1.0


def test_wilson_reports_its_confidence_and_width() -> None:
    interval = wilson_interval(7, 10, confidence=0.9)
    assert interval.confidence == 0.9
    assert interval.defined
    assert interval.width == pytest.approx(interval.high - interval.low)
    assert interval.contains(0.7)
    assert not interval.contains(0.1)


def test_numpy_integer_counts_are_accepted() -> None:
    assert wilson_interval(np.int64(7), np.int32(10)) == wilson_interval(7, 10)  # type: ignore[arg-type]


def test_z_value_matches_the_normal_quantile() -> None:
    assert z_value() == pytest.approx(1.959963984540054, abs=1e-12)
    assert z_value(0.9) == pytest.approx(1.6448536269514722, abs=1e-12)


def test_newcombe_is_antisymmetric() -> None:
    forward = newcombe_interval(56, 70, 48, 80)
    backward = newcombe_interval(48, 80, 56, 70)
    assert (backward.low, backward.high) == pytest.approx((-forward.high, -forward.low), abs=1e-15)


def test_newcombe_with_no_trials_on_either_side_is_undefined() -> None:
    for counts in [(0, 0, 3, 4), (3, 4, 0, 0), (0, 0, 0, 0)]:
        interval = newcombe_interval(*counts)
        assert not interval.defined
        assert not interval.excludes_zero()


def test_excludes_zero() -> None:
    assert Interval(0.01, 0.3, 0.95).excludes_zero()
    assert Interval(-0.3, -0.01, 0.95).excludes_zero()
    assert not Interval(-0.1, 0.3, 0.95).excludes_zero()
    assert not Interval(0.0, 0.3, 0.95).excludes_zero()


@pytest.mark.parametrize(
    ("successes", "trials"),
    [(11, 10), (-1, 10), (0, -1), (0.5, 10), (7, 10.0), (True, 10), (7, "10"), (None, 10)],
)
def test_impossible_or_non_integer_counts_are_rejected(successes: object, trials: object) -> None:
    with pytest.raises(StatsInputError) as caught:
        wilson_interval(successes, trials)  # type: ignore[arg-type]
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value, BenchtopError)
    assert caught.value.fix


def test_newcombe_error_names_the_policy_with_bad_counts() -> None:
    with pytest.raises(StatsInputError, match="policy B"):
        newcombe_interval(3, 4, 5, 4)
    with pytest.raises(StatsInputError, match="policy A"):
        newcombe_interval(-3, 4, 1, 4)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 95, -0.5, math.nan, True, "0.95"])
def test_invalid_confidence_is_rejected(confidence: object) -> None:
    with pytest.raises(StatsInputError, match="confidence"):
        wilson_interval(7, 10, confidence)  # type: ignore[arg-type]
    with pytest.raises(StatsInputError, match="confidence"):
        newcombe_interval(7, 10, 3, 10, confidence)  # type: ignore[arg-type]


def test_invalid_confidence_is_rejected_even_without_trials() -> None:
    with pytest.raises(StatsInputError):
        wilson_interval(0, 0, 1.5)


def test_as_dict_is_json_ready() -> None:
    assert wilson_interval(0, 0).as_dict() == {"low": None, "high": None, "confidence": 0.95}
    shown = wilson_interval(9, 10).as_dict()
    assert shown["low"] == pytest.approx(0.596, abs=1e-3)
    assert shown["high"] == pytest.approx(0.982, abs=1e-3)


def test_confidence_too_close_to_one_is_rejected_cleanly() -> None:
    with pytest.raises(StatsInputError, match="confidence"):
        z_value(math.nextafter(1.0, 0.0))


def test_numpy_float_confidence_is_accepted() -> None:
    interval = wilson_interval(7, 10, np.float32(0.9))  # type: ignore[arg-type]
    assert interval.confidence == pytest.approx(0.9)
    assert type(interval.confidence) is float


def test_corrupted_huge_counts_are_rejected_with_advice() -> None:
    with pytest.raises(StatsInputError, match="more than the statistics support"):
        wilson_interval(1, 10**16)
    with pytest.raises(StatsInputError):
        newcombe_interval(1, 2, 10**400, 10**400)
