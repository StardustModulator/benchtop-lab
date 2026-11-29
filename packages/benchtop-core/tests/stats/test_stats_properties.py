# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Property tests: the intervals and planning helpers move in the directions the statistics require."""

import math

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from benchtop_core.stats import (
    episodes_for_width,
    episodes_to_clear,
    min_successes,
    newcombe_bounds,
    newcombe_interval,
    wilson_bounds,
    wilson_interval,
    z_value,
)

# Fixed examples and no deadline, so CI cannot flake and a failure reproduces (as in benchtop-sim's tests).
DETERMINISTIC = settings(derandomize=True, deadline=None)
TRIALS = st.integers(min_value=1, max_value=5000)
CONFIDENCE = st.floats(min_value=0.5, max_value=0.999)
FRACTION = st.floats(min_value=0.0, max_value=1.0)


@st.composite
def counts(draw: st.DrawFn) -> tuple[int, int]:
    trials = draw(TRIALS)
    return draw(st.integers(min_value=0, max_value=trials)), trials


@DETERMINISTIC
@given(counts(), CONFIDENCE)
def test_wilson_lies_in_zero_one_and_contains_the_point_estimate(
    pair: tuple[int, int], confidence: float
) -> None:
    successes, trials = pair
    interval = wilson_interval(successes, trials, confidence)
    assert 0.0 <= interval.low <= successes / trials <= interval.high <= 1.0


@DETERMINISTIC
@given(counts(), CONFIDENCE)
def test_wilson_bounds_never_decrease_with_more_successes(pair: tuple[int, int], confidence: float) -> None:
    successes, trials = pair
    assume(successes < trials)
    fewer = wilson_interval(successes, trials, confidence)
    more = wilson_interval(successes + 1, trials, confidence)
    assert more.low >= fewer.low
    assert more.high >= fewer.high


@DETERMINISTIC
@given(counts(), st.integers(min_value=2, max_value=20))
def test_wilson_narrows_with_more_episodes_at_the_same_rate(pair: tuple[int, int], factor: int) -> None:
    successes, trials = pair
    base = wilson_interval(successes, trials)
    scaled = wilson_interval(factor * successes, factor * trials)
    assert scaled.width < base.width
    assert scaled.low >= base.low - 1e-12
    assert scaled.high <= base.high + 1e-12


@DETERMINISTIC
@given(counts(), CONFIDENCE, CONFIDENCE)
def test_wilson_intervals_are_nested_by_confidence(
    pair: tuple[int, int], first: float, second: float
) -> None:
    assume(abs(first - second) > 1e-9)
    narrow_level, wide_level = sorted((first, second))
    narrow = wilson_interval(*pair, confidence=narrow_level)
    wide = wilson_interval(*pair, confidence=wide_level)
    assert wide.low <= narrow.low + 1e-12
    assert wide.high >= narrow.high - 1e-12


@DETERMINISTIC
@given(counts(), counts(), CONFIDENCE)
def test_newcombe_contains_the_observed_difference_and_stays_in_range(
    a: tuple[int, int], b: tuple[int, int], confidence: float
) -> None:
    interval = newcombe_interval(*a, *b, confidence)
    difference = a[0] / a[1] - b[0] / b[1]
    assert -1.0 <= interval.low <= difference + 1e-12
    assert difference - 1e-12 <= interval.high <= 1.0


@DETERMINISTIC
@given(counts(), counts())
def test_newcombe_moves_with_each_policy_in_the_right_direction(
    a: tuple[int, int], b: tuple[int, int]
) -> None:
    assume(a[0] < a[1] and b[0] < b[1])
    base = newcombe_interval(*a, *b)
    better_a = newcombe_interval(a[0] + 1, a[1], *b)
    better_b = newcombe_interval(*a, b[0] + 1, b[1])
    assert better_a.low >= base.low - 1e-12
    assert better_a.high >= base.high - 1e-12
    assert better_b.low <= base.low + 1e-12
    assert better_b.high <= base.high + 1e-12


@DETERMINISTIC
@given(counts(), counts())
def test_newcombe_is_antisymmetric(a: tuple[int, int], b: tuple[int, int]) -> None:
    forward = newcombe_interval(*a, *b)
    backward = newcombe_interval(*b, *a)
    assert math.isclose(backward.low, -forward.high, abs_tol=1e-12)
    assert math.isclose(backward.high, -forward.low, abs_tol=1e-12)


@DETERMINISTIC
@given(FRACTION, st.integers(min_value=1, max_value=10**6), st.integers(min_value=1, max_value=10**6))
def test_wilson_width_shrinks_and_lower_bound_rises_with_episodes(
    rate: float, first: int, second: int
) -> None:
    # The planning helpers bisect over the episode count; this is the monotonicity that makes it valid.
    assume(first != second)
    fewer, more = sorted((first, second))
    z = z_value()
    low_few, high_few = wilson_bounds(rate, fewer, z)
    low_more, high_more = wilson_bounds(rate, more, z)
    assert high_more - low_more <= high_few - low_few + 1e-12
    assert low_more >= low_few - 1e-12
    assert high_more <= high_few + 1e-12


@DETERMINISTIC
@given(
    FRACTION, FRACTION, st.integers(min_value=1, max_value=10**6), st.integers(min_value=1, max_value=10**6)
)
def test_newcombe_moves_away_from_zero_with_episodes(
    rate_a: float, rate_b: float, first: int, second: int
) -> None:
    assume(first != second)
    fewer, more = sorted((first, second))
    z = z_value()
    low_few, high_few = newcombe_bounds(rate_a, fewer, rate_b, fewer, z)
    low_more, high_more = newcombe_bounds(rate_a, more, rate_b, more, z)
    assert low_more >= low_few - 1e-12
    assert high_more <= high_few + 1e-12


@DETERMINISTIC
@given(st.integers(min_value=1, max_value=400), FRACTION)
def test_min_successes_is_the_boundary_of_passing(trials: int, threshold: float) -> None:
    needed = min_successes(trials, threshold)
    if needed is None:
        assert wilson_interval(trials, trials).low < threshold
    else:
        assert wilson_interval(needed, trials).low >= threshold
        assert needed == 0 or wilson_interval(needed - 1, trials).low < threshold


@DETERMINISTIC
@given(st.integers(min_value=1, max_value=400), FRACTION, FRACTION)
def test_min_successes_never_decreases_with_a_stricter_threshold(
    trials: int, first: float, second: float
) -> None:
    easy, hard = sorted((first, second))
    needed_easy, needed_hard = min_successes(trials, easy), min_successes(trials, hard)
    if needed_hard is not None:
        assert needed_easy is not None
        assert needed_easy <= needed_hard


@DETERMINISTIC
@given(FRACTION, st.floats(min_value=0.02, max_value=1.0), st.floats(min_value=0.02, max_value=1.0))
def test_a_narrower_target_never_needs_fewer_episodes(rate: float, first: float, second: float) -> None:
    narrow, wide = sorted((first, second))
    needed_narrow, needed_wide = episodes_for_width(rate, narrow), episodes_for_width(rate, wide)
    assert needed_narrow is not None
    assert needed_wide is not None
    assert needed_wide <= needed_narrow


@DETERMINISTIC
@given(st.floats(min_value=0.05, max_value=1.0), st.floats(min_value=0.0, max_value=0.95))
def test_a_higher_rate_never_needs_more_episodes_to_clear(rate: float, threshold: float) -> None:
    assume(rate - threshold > 0.02)
    better = min(1.0, rate + 0.01)
    needed, needed_better = episodes_to_clear(rate, threshold), episodes_to_clear(better, threshold)
    assert needed is not None
    assert needed_better is not None
    assert needed_better <= needed
