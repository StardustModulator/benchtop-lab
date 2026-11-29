# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The episodes-needed helpers return the smallest count that answers their question."""

import math

import numpy as np
import pytest

from benchtop_core.stats import (
    StatsInputError,
    episodes_for_width,
    episodes_to_clear,
    episodes_to_separate,
    min_successes,
    newcombe_bounds,
    newcombe_interval,
    wilson_bounds,
    wilson_interval,
    z_value,
)


def test_plan_example_13_successes_of_20_for_a_lower_bound_of_040() -> None:
    # PLAN §7.2: "on 20 real trials, a lower bound >= 0.40 needs at least 13 successes".
    assert min_successes(20, 0.40) == 13
    assert wilson_interval(13, 20).low >= 0.40 > wilson_interval(12, 20).low


@pytest.mark.parametrize("threshold", [0.0, 0.05, 0.4, 0.6, 0.8, 0.9, 0.95])
@pytest.mark.parametrize("trials", [1, 2, 5, 10, 20, 50, 100])
def test_min_successes_matches_a_brute_force_search(trials: int, threshold: float) -> None:
    passing = [k for k in range(trials + 1) if wilson_interval(k, trials).low >= threshold]
    assert min_successes(trials, threshold) == (passing[0] if passing else None)


def test_min_successes_is_none_when_a_perfect_record_falls_short() -> None:
    assert wilson_interval(5, 5).low < 0.9
    assert min_successes(5, 0.9) is None
    assert min_successes(0, 0.0) is None
    assert min_successes(100, 1.0) is None


def test_min_successes_depends_on_confidence() -> None:
    assert min_successes(20, 0.40, confidence=0.80) < min_successes(20, 0.40, confidence=0.99)  # type: ignore[operator]


def _width(rate: float, trials: int) -> float:
    low, high = wilson_bounds(rate, trials, z_value())
    return high - low


@pytest.mark.parametrize("rate", [0.0, 0.05, 0.3, 0.5, 0.7, 0.85, 1.0])
@pytest.mark.parametrize("width", [0.05, 0.10, 0.2, 0.5])
def test_episodes_for_width_is_the_smallest_sufficient_count(rate: float, width: float) -> None:
    needed = episodes_for_width(rate, width)
    assert needed is not None
    assert _width(rate, needed) <= width
    assert needed == 1 or _width(rate, needed - 1) > width


def test_episodes_for_width_agrees_with_the_counting_interval() -> None:
    needed = episodes_for_width(0.7, 0.10)
    assert needed == 320
    assert wilson_interval(224, 320).width <= 0.10 < wilson_interval(223, 319).width


def test_episodes_for_width_gives_up_beyond_the_limit() -> None:
    assert episodes_for_width(0.5, 0.001, max_episodes=1000) is None
    assert episodes_for_width(0.5, 1.0) == 1


@pytest.mark.parametrize(
    ("rate", "threshold"), [(0.7, 0.6), (0.85, 0.4), (1.0, 0.9), (0.5, 0.45), (0.2, 0.1)]
)
def test_episodes_to_clear_is_the_smallest_sufficient_count(rate: float, threshold: float) -> None:
    needed = episodes_to_clear(rate, threshold)
    assert needed is not None
    z = z_value()
    assert wilson_bounds(rate, needed, z)[0] >= threshold
    assert needed == 1 or wilson_bounds(rate, needed - 1, z)[0] < threshold


def test_episodes_to_clear_matches_the_concept_page_claim() -> None:
    # docs/concepts/wilson-interval.md: at a 70% rate, "at least 60%" needs about 100 episodes.
    needed = episodes_to_clear(0.7, 0.6)
    assert needed is not None
    assert 90 <= needed <= 100


def test_episodes_to_clear_cannot_lift_the_bound_above_the_rate() -> None:
    assert episodes_to_clear(0.4, 0.4) is None
    assert episodes_to_clear(0.3, 0.4) is None
    assert episodes_to_clear(0.0, 0.0) == 1
    assert episodes_to_clear(0.4000001, 0.4, max_episodes=1000) is None


@pytest.mark.parametrize(("rate_a", "rate_b"), [(0.9, 0.8), (0.8, 0.6), (0.3, 0.9), (1.0, 0.0), (0.55, 0.5)])
def test_episodes_to_separate_is_the_smallest_sufficient_count(rate_a: float, rate_b: float) -> None:
    needed = episodes_to_separate(rate_a, rate_b)
    assert needed is not None
    z = z_value()

    def resolved(trials: int) -> bool:
        low, high = newcombe_bounds(rate_a, trials, rate_b, trials, z)
        return low > 0.0 or high < 0.0

    assert resolved(needed)
    assert needed == 1 or not resolved(needed - 1)
    assert episodes_to_separate(rate_b, rate_a) == needed


def test_episodes_to_separate_agrees_with_the_counting_interval() -> None:
    needed = episodes_to_separate(0.9, 0.8)
    assert needed == 100
    assert newcombe_interval(90, 100, 80, 100).excludes_zero()


def test_equal_rates_cannot_be_separated() -> None:
    assert episodes_to_separate(0.5, 0.5) is None
    assert episodes_to_separate(0.51, 0.5, max_episodes=100) is None


@pytest.mark.parametrize("bad", [-0.1, 1.5, 40, math.nan, math.inf, True, "0.4"])
def test_fractions_outside_zero_to_one_are_rejected(bad: object) -> None:
    with pytest.raises(StatsInputError):
        min_successes(20, bad)  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        episodes_for_width(bad, 0.1)  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        episodes_to_clear(0.7, bad)  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        episodes_to_separate(bad, 0.5)  # type: ignore[arg-type]


def test_zero_width_and_bad_limits_are_rejected() -> None:
    with pytest.raises(StatsInputError, match="width"):
        episodes_for_width(0.5, 0.0)
    for limit in (0, -5, 2.5, True):
        with pytest.raises(StatsInputError, match="max_episodes"):
            episodes_for_width(0.5, 0.1, max_episodes=limit)  # type: ignore[arg-type]


def test_bad_trials_and_confidence_are_rejected() -> None:
    with pytest.raises(StatsInputError):
        min_successes(-1, 0.4)
    with pytest.raises(StatsInputError):
        min_successes(20, 0.4, confidence=95)
    with pytest.raises(StatsInputError):
        episodes_to_clear(0.7, 0.6, confidence=0.0)


def test_max_episodes_is_checked_even_when_the_answer_is_immediate() -> None:
    with pytest.raises(StatsInputError, match="max_episodes"):
        episodes_to_clear(0.3, 0.4, max_episodes=0)
    with pytest.raises(StatsInputError, match="max_episodes"):
        episodes_to_separate(0.5, 0.5, max_episodes=-1)


def test_numpy_scalars_are_accepted() -> None:
    assert episodes_for_width(np.float32(0.7), 0.10, max_episodes=np.int64(1000)) == 320  # type: ignore[arg-type]
    assert min_successes(np.int64(20), np.float64(0.40)) == 13  # type: ignore[arg-type]
