# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Plain-language interpretation: exact wording for typical results, and numbers that match the verdict."""

import math
import re
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_core.stats import (
    Interpretation,
    StatsInputError,
    describe_difference,
    describe_success,
    describe_threshold,
    format_percent,
    format_points,
    newcombe_interval,
    wilson_interval,
)

# Fixed examples and no deadline, so CI cannot flake and a failure reproduces (as in benchtop-sim's tests).
DETERMINISTIC = settings(derandomize=True, deadline=None, max_examples=300)
COUNTS = st.integers(min_value=1, max_value=300).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n)))
MINUS = "\N{MINUS SIGN}"
NBSP = "\N{NO-BREAK SPACE}"


def _plain(interpretation: Interpretation) -> str:
    return str(interpretation).replace(NBSP, " ")


def test_success_with_a_wide_interval_suggests_more_episodes() -> None:
    result = describe_success(17, 20)
    assert result.headline == "17 of 20 episodes succeeded (85%)."
    assert result.details == (
        "With 95% confidence the true success rate is between 64% and 95%.",
        f"The interval spans 31{NBSP}percentage points.",
        "If the rate held at 85%, about 196 episodes in total (176 more) would narrow it to"
        f" 10{NBSP}percentage points.",
    )


def test_success_with_a_narrow_interval_says_so() -> None:
    result = describe_success(95, 100)
    assert result.details[-1] == "That is within the 10-point target width."


def test_success_width_matches_the_bounds_shown() -> None:
    # 7 of 10 is [0.397, 0.892]: shown as 40% and 89%, so the width must read 49, not round(49.5) = 50.
    text = _plain(describe_success(7, 10))
    assert "between 40% and 89%" in text
    assert "spans 49 percentage points" in text


def test_success_handles_no_episodes_and_singular_wording() -> None:
    assert describe_success(0, 0).headline == "No episodes were run, so there is no success rate to report."
    assert describe_success(1, 1).headline == "1 of 1 episode succeeded (100%)."
    assert describe_success(1234, 2000).headline == "1,234 of 2,000 episodes succeeded (62%)."


def test_success_uses_the_requested_confidence_and_target() -> None:
    text = _plain(describe_success(17, 20, confidence=0.9, target_width=0.25))
    assert "With 90% confidence" in text
    assert "to 25 percentage points" in text
    assert "99.5% confidence" in str(describe_success(17, 20, confidence=0.995))


def test_threshold_met_on_the_plan_example() -> None:
    result = describe_threshold(13, 20, 0.40)
    assert result.headline == (
        "Meets the criterion: the lower bound of the 95% interval is 43%, at or above the required 40%."
    )
    assert result.details == (
        "The criterion uses the lower bound rather than the observed rate (65%), so a lucky streak cannot"
        " pass.",
        "With 20 episodes, a lower bound of at least 40% needs at least 13 successes.",
    )


def test_threshold_missed_with_a_promising_rate_gives_a_plan() -> None:
    result = describe_threshold(12, 20, 0.40)
    assert result.headline.startswith(
        "Does not meet the criterion yet: the lower bound of the 95% interval is 38%"
    )
    assert result.details[-1] == (
        "If the rate held at 60%, about 24 episodes in total would lift the lower bound to 40%; new episodes"
        " vary, so plan for more."
    )


def test_threshold_missed_with_a_low_rate_says_the_policy_must_improve() -> None:
    assert "below 40%, so more episodes alone will not" in describe_threshold(6, 20, 0.40).details[-1]
    assert "equal to 40%" in describe_threshold(8, 20, 0.40).details[-1]


def test_threshold_out_of_reach_for_the_episode_count() -> None:
    result = describe_threshold(5, 5, 0.90)
    assert result.details[-1] == (
        "With only 5 episodes even a perfect record cannot reach 90%; it takes at least 35 episodes."
    )


def test_threshold_with_no_episodes() -> None:
    result = describe_threshold(0, 0, 0.4)
    assert result.headline == "No episodes were run, so the criterion cannot be checked."


def test_threshold_precision_follows_the_threshold() -> None:
    result = describe_threshold(8, 10, 0.425)
    assert "is 49.0%, at or above the required 42.5%" in result.headline


def _percents(text: str) -> list[Decimal]:
    return [Decimal(value) for value in re.findall(r"(\d+(?:\.\d+)?)%", text)]


def _assert_threshold_text_is_consistent(successes: int, trials: int, threshold: float) -> None:
    result = describe_threshold(successes, trials, threshold)
    passed = wilson_interval(successes, trials).low >= threshold
    assert result.verdict == ("meets" if passed else "below")
    assert result.headline.startswith("Meets") is passed
    _, shown_low, shown_required = _percents(result.headline)
    assert (shown_low >= shown_required) is passed, result.headline
    rate = successes / trials
    (shown_rate,) = _percents(result.details[0])
    for sentence in result.details[1:]:
        if sentence.startswith("If the rate held at"):
            held, target = _percents(sentence)
            assert held == shown_rate
            assert held > target, sentence
        if sentence.startswith("The observed rate is itself"):
            (target,) = _percents(sentence)
            assert (shown_rate < target) if rate < threshold else (shown_rate == target), sentence


@DETERMINISTIC
@given(COUNTS, st.floats(min_value=0.0, max_value=1.0))
def test_shown_numbers_never_contradict_the_verdict(pair: tuple[int, int], threshold: float) -> None:
    _assert_threshold_text_is_consistent(*pair, threshold)


@DETERMINISTIC
@given(COUNTS, st.sampled_from([-1e-3, -1e-7, -1e-12, 0.0, 1e-12, 1e-7, 1e-3]), st.sampled_from([-1, 0, 1]))
def test_thresholds_right_at_the_lower_bound_stay_consistent(
    pair: tuple[int, int], offset: float, ulps: int
) -> None:
    # Regression (S24 review): a threshold 3e-7 below a real lower bound read "40.3831% ... at or above the
    # required 40.3832%". Thresholds a hair either side of the bound are the hardest case for rounding.
    threshold = wilson_interval(*pair).low + offset
    for _ in range(abs(ulps)):
        threshold = math.nextafter(threshold, math.copysign(math.inf, ulps))
    _assert_threshold_text_is_consistent(*pair, min(1.0, max(0.0, threshold)))


def test_reviewer_counterexample_now_reads_consistently() -> None:
    threshold = wilson_interval(50, 100).low - 3e-7
    result = describe_threshold(50, 100, threshold)
    assert result.verdict == "meets"
    assert "is 40.3831%, at or above the required 40.3831%" in result.headline


def test_rate_gets_the_precision_it_needs_beside_the_threshold() -> None:
    # 667 of 2,000 is 33.35%: shown as 33% next to a 33.3% threshold it would look below it.
    result = describe_threshold(667, 2000, 0.333)
    assert "observed rate (33.4%)" in result.details[0]
    assert "If the rate held at 33.4%" in result.details[-1]
    assert "to 33.3%" in result.details[-1]


def test_threshold_zero_does_not_mention_zero_successes() -> None:
    result = describe_threshold(5, 20, 0.0)
    assert result.verdict == "meets"
    assert "0 successes" not in str(result)


def test_difference_resolved_names_the_better_policy() -> None:
    result = describe_difference(56, 70, 48, 80, labels=("ACT", "MLP"))
    assert result.headline == (
        f"ACT has the higher success rate: ACT {MINUS} MLP is +20{NBSP}percentage points (95% interval +5 to"
        " +33), and the interval excludes zero."
    )
    assert result.details == ("ACT succeeded in 56 of 70 episodes (80%), MLP in 48 of 80 (60%).",)


def test_difference_resolved_the_other_way() -> None:
    result = describe_difference(3, 10, 9, 10, labels=("ACT", "MLP"))
    assert result.headline.startswith(f"MLP has the higher success rate: ACT {MINUS} MLP is {MINUS}60")
    assert f"interval {MINUS}81 to {MINUS}17" in result.headline


def test_difference_unresolved_never_claims_a_winner() -> None:
    result = describe_difference(9, 10, 8, 10)
    text = _plain(result)
    assert result.headline.startswith("These episodes cannot tell A and B apart")
    assert "higher success rate" not in text
    assert "not evidence that the two are equal" in text
    assert "about 100 episodes per policy would resolve" in text


def test_difference_with_identical_rates() -> None:
    text = _plain(describe_difference(5, 10, 5, 10))
    assert f"A {MINUS} B is 0 percentage points" in text
    assert "rates are identical" in text


def test_difference_needs_episodes_on_both_sides() -> None:
    result = describe_difference(0, 0, 3, 4, labels=("ACT", "MLP"))
    assert result.headline == "ACT has no finished episodes, so ACT and MLP cannot be compared."
    assert describe_difference(3, 4, 0, 0).headline.startswith("B has no finished episodes")


@pytest.mark.parametrize(
    "labels", [("", "B"), ("A", "  "), ("ACT", "ACT"), ("A",), ("A", "B", "C"), ("A", 2), "AB"]
)
def test_difference_rejects_labels_that_cannot_tell_policies_apart(labels: object) -> None:
    with pytest.raises(StatsInputError, match="labels"):
        describe_difference(1, 2, 1, 2, labels=labels)  # type: ignore[arg-type]


@DETERMINISTIC
@given(COUNTS, COUNTS)
def test_difference_verdict_matches_the_interval(a: tuple[int, int], b: tuple[int, int]) -> None:
    result = describe_difference(*a, *b)
    interval = newcombe_interval(*a, *b)
    assert ("higher success rate" in result.headline) is interval.excludes_zero()
    expected = "unresolved"
    if interval.excludes_zero():
        expected = "first_higher" if interval.low > 0 else "second_higher"
    assert result.verdict == expected
    rate_a, rate_b = _percents(result.details[0])
    assert (rate_a > rate_b) is (a[0] / a[1] > b[0] / b[1])
    assert (rate_a == rate_b) is (a[0] / a[1] == b[0] / b[1])
    if interval.excludes_zero():
        shown = re.search(r"interval (\S+) to (\S+)\)", result.headline)
        assert shown is not None
        signs = {value[0] for value in shown.groups()}
        assert signs == ({"+"} if interval.low > 0 else {MINUS}), "a resolved interval must not show zero"


def test_format_percent_rounding_modes() -> None:
    assert format_percent(0.853) == "85%"
    assert format_percent(0.3999, rounding="down") == "39%"
    assert format_percent(0.29, rounding="down") == "29%"
    assert format_percent(0.4001, rounding="up") == "41%"
    assert format_percent(0.4, rounding="up") == "40%"
    assert format_percent(0.425, decimals=1) == "42.5%"
    assert format_percent(-0.05) == f"{MINUS}5%"
    assert format_percent(-0.001) == "0%"
    assert format_percent(math.nan) == "n/a"


def test_format_points_keeps_the_sign_of_tiny_differences() -> None:
    assert format_points(0.2) == "+20"
    assert format_points(-0.05) == f"{MINUS}5"
    assert format_points(0.0) == "0"
    assert format_points(0.003) == "+0.3"
    assert format_points(-0.00004) == f"{MINUS}0.004"
    assert format_points(1e-9) == "+0.001"
    assert format_points(math.nan) == "n/a"


def test_interpretation_reads_as_one_paragraph() -> None:
    assert str(Interpretation("estimate", "Headline.", ("One.", "Two."))) == "Headline. One. Two."
    assert str(Interpretation("no_data", "Only.")) == "Only."


def test_verdicts() -> None:
    assert describe_success(17, 20).verdict == "estimate"
    assert describe_success(0, 0).verdict == "no_data"
    assert describe_threshold(13, 20, 0.4).verdict == "meets"
    assert describe_threshold(12, 20, 0.4).verdict == "below"
    assert describe_threshold(0, 0, 0.4).verdict == "no_data"
    assert describe_difference(56, 70, 48, 80).verdict == "first_higher"
    assert describe_difference(48, 80, 56, 70).verdict == "second_higher"
    assert describe_difference(9, 10, 8, 10).verdict == "unresolved"
    assert describe_difference(0, 0, 8, 10).verdict == "no_data"


def test_width_near_the_target_gets_a_decimal() -> None:
    # 175 of 350 spans 10.4 points: "spans 10 ... would narrow it to 10" would contradict itself.
    text = str(describe_success(175, 350)).replace(NBSP, " ")
    assert "spans 10.4 percentage points" in text
    assert "would narrow it to 10 percentage points" in text


def test_nearly_equal_rates_are_shown_apart() -> None:
    result = describe_difference(502, 1000, 499, 1000)
    assert "(50.2%)" in result.details[0]
    assert "(49.9%)" in result.details[0]


def test_numpy_inputs_are_accepted() -> None:
    assert describe_threshold(np.int64(13), np.int64(20), np.float32(0.4)).verdict == "meets"  # type: ignore[arg-type]
    assert "95% confidence" in str(describe_success(17, 20, confidence=np.float64(0.95)))


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(StatsInputError):
        describe_success(21, 20)
    with pytest.raises(StatsInputError):
        describe_success(1, 2, target_width=0.0)
    with pytest.raises(StatsInputError):
        describe_threshold(1, 2, 40)
    with pytest.raises(StatsInputError):
        describe_difference(3, 2, 1, 2)


def test_planning_sentences_are_left_out_when_the_answer_is_impractical() -> None:
    # Each case needs more than MAX_PLANNED_EPISODES episodes, so the text leaves the sentence out.
    assert not any("episodes in total" in d for d in describe_success(17, 20, target_width=0.0001).details)
    assert "plan for more" not in str(describe_threshold(400_001, 1_000_000, 0.40))
    assert "per policy" not in str(describe_difference(500_001, 1_000_000, 500_000, 1_000_000))
