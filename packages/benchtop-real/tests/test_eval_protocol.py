# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The real evaluation protocol: zones, the trial plan and the answers the logger accepts."""

from __future__ import annotations

from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from benchtop_real.evaluation import (
    CATEGORY_INFO,
    FAILURE_CATEGORIES,
    MAX_TRIALS,
    MIN_TRIALS,
    ZONE_IDS,
    ZONES,
    parse_category,
    parse_outcome,
    plan_trials,
)
from benchtop_real.evaluation.protocol import zone


def test_zones_run_row_by_row_from_the_robot() -> None:
    assert ZONE_IDS == ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3")
    assert zone("a1").name == "near left"
    assert zone(" C3 ").name == "far right"
    assert (zone("B2").row, zone("B2").column) == (1, 1)
    assert len({(item.row, item.column) for item in ZONES}) == 9
    with pytest.raises(KeyError):
        zone("D1")


def test_twenty_trials_give_two_per_zone_plus_two_in_different_zones() -> None:
    plan = plan_trials(20, seed=0)
    counts = Counter(plan)
    assert len(plan) == 20
    assert set(counts) == set(ZONE_IDS)
    assert sorted(counts.values()) == [2] * 7 + [3] * 2


def test_the_plan_is_reproducible_and_shuffled() -> None:
    assert plan_trials(20, seed=7) == plan_trials(20, seed=7)
    assert plan_trials(20, seed=7) != plan_trials(20, seed=8)
    plan = plan_trials(18, seed=0)
    assert plan != tuple(zone_id for zone_id in ZONE_IDS for _ in range(2)), "the order must be shuffled"


@given(trials=st.integers(MIN_TRIALS, MAX_TRIALS), seed=st.integers(0, 2**32))
def test_every_plan_is_balanced(trials: int, seed: int) -> None:
    counts = Counter(plan_trials(trials, seed))
    per_zone = trials // 9
    assert sum(counts.values()) == trials
    assert set(counts) == set(ZONE_IDS)
    assert set(counts.values()) <= {per_zone, per_zone + 1}
    assert sum(value == per_zone + 1 for value in counts.values()) == trials % 9


@pytest.mark.parametrize(("trials", "seed"), [(8, 0), (201, 0), (20, -1)])
def test_plans_out_of_range_are_refused(trials: int, seed: int) -> None:
    with pytest.raises(ValueError, match=r"trials|seed"):
        plan_trials(trials, seed)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("s", "success"), (" Success ", "success"), ("Y", "success"), ("f", "failure"), ("FAIL", "failure")],
)
def test_outcomes_accept_short_and_long_answers(text: str, expected: str) -> None:
    assert parse_outcome(text) == expected


@pytest.mark.parametrize("text", ["", "q", "maybe", "sf", "1", "0"])
def test_unreadable_outcomes_are_none(text: str) -> None:
    assert parse_outcome(text) is None


def test_categories_by_number_or_name() -> None:
    assert parse_category("1") == FAILURE_CATEGORIES[0] == "never_reached"
    assert parse_category(str(len(FAILURE_CATEGORIES))) == "other"
    assert parse_category("Missed grasp") == "missed_grasp"
    assert parse_category("safety-stop") == "safety_stop"


@pytest.mark.parametrize("text", ["0", "13", "", "grasp", "-1", "\N{ARABIC-INDIC DIGIT ONE}"])
def test_unreadable_categories_are_none(text: str) -> None:
    assert parse_category(text) is None


def test_every_category_has_a_title_and_a_sentence() -> None:
    assert FAILURE_CATEGORIES[-2:] == ("safety_stop", "other")
    for info in CATEGORY_INFO.values():
        assert info.title[0].isupper()
        assert info.summary.endswith(".")
