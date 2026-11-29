# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Plain-language interpretation: exact wording for typical results, and numbers that match the verdict."""

import math
import re

import pytest
from hypothesis import given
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
        "The criterion uses the lower bound rather than the observed rate (65%), so a lucky run of a few"
        " episodes cannot pass.",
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


@given(
    st.integers(min_value=1, max_value=300).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
    st.sampled_from([0.1, 0.25, 0.4, 0.425, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 0.333, 0.6667]),
)
def test_shown_lower_bound_never_contradicts_the_verdict(pair: tuple[int, int], threshold: float) -> None:
    successes, trials = pair
    result = describe_threshold(successes, trials, threshold)
    shown_low, shown_required = (
        float(value) for value in re.findall(r"(\d+(?:\.\d+)?)%", result.headline)[1:3]
    )
    passed = wilson_interval(successes, trials).low >= threshold
    assert result.headline.startswith("Meets") is passed
    assert (shown_low >= shown_required) is passed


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


@pytest.mark.parametrize("labels", [("", "B"), ("A", "  "), ("ACT", "ACT")])
def test_difference_rejects_labels_that_cannot_tell_policies_apart(labels: tuple[str, str]) -> None:
    with pytest.raises(StatsInputError, match="labels"):
        describe_difference(1, 2, 1, 2, labels=labels)


@given(
    st.integers(min_value=1, max_value=200).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
    st.integers(min_value=1, max_value=200).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
)
def test_difference_verdict_matches_the_interval(a: tuple[int, int], b: tuple[int, int]) -> None:
    result = describe_difference(*a, *b)
    interval = newcombe_interval(*a, *b)
    assert ("higher success rate" in result.headline) is interval.excludes_zero()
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
    assert str(Interpretation("Headline.", ("One.", "Two."))) == "Headline. One. Two."
    assert str(Interpretation("Only.")) == "Only."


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
