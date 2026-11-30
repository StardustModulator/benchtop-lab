# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoring rules (ADR-019): penalties per finding, per check, and the 0 to 100 score."""

import math

import pytest

from benchtop_data.scoring import (
    ERROR_CAP,
    WARNING_FLOOR,
    CheckStatus,
    Severity,
    check_penalty,
    overall_score,
    status_for,
)

E, W, INFO = Severity.ERROR, Severity.WARNING, Severity.INFO


def test_no_findings_or_infos_cost_nothing() -> None:
    assert check_penalty([], 20) == 0.0
    assert check_penalty([(INFO, ()), (INFO, (1, 2))], 20) == 0.0


def test_any_error_costs_the_whole_share() -> None:
    assert check_penalty([(E, (3,))], 20) == 1.0
    assert check_penalty([(W, ()), (E, ())], 20) == 1.0


def test_warnings_cost_the_floor_plus_the_share_of_episodes_they_name() -> None:
    assert check_penalty([(W, ())], 20) == WARNING_FLOOR  # dataset-wide: the floor only
    assert check_penalty([(W, (0, 1))], 20) == pytest.approx(0.2 + 0.8 * 2 / 20)
    assert check_penalty([(W, tuple(range(20)))], 20) == pytest.approx(1.0)


def test_splitting_a_problem_into_findings_changes_nothing() -> None:
    """ADR-019: one episode idle at both ends costs the same as one finding naming it once."""
    once = check_penalty([(W, (4,))], 20)
    assert check_penalty([(W, (4,)), (W, (4,))], 20) == once
    assert check_penalty([(W, (4,)), (W, ()), (INFO, (5,))], 20) == once
    assert check_penalty([(W, (4,)), (W, (5,))], 20) == check_penalty([(W, (4, 5))], 20)


def test_extent_is_capped_and_safe_without_episodes() -> None:
    assert check_penalty([(W, (0, 1, 2))], 2) == 1.0
    assert check_penalty([(W, (0,))], 0) == WARNING_FLOOR


def test_status_follows_the_worst_finding() -> None:
    assert status_for([]) is CheckStatus.PASSED
    assert status_for([Severity.INFO]) is CheckStatus.PASSED
    assert status_for([Severity.INFO, Severity.WARNING]) is CheckStatus.WARNED
    assert status_for([Severity.WARNING, Severity.ERROR]) is CheckStatus.FAILED


def test_severity_rank_orders_errors_first() -> None:
    assert sorted(Severity, key=lambda s: s.rank) == [Severity.ERROR, Severity.WARNING, Severity.INFO]


def test_score_is_the_weighted_share_kept_rounded_down() -> None:
    assert overall_score([(20, 0.0), (10, 0.0)], has_error=False) == 100
    assert overall_score([(20, 0.0), (10, 0.5)], has_error=False) == math.floor(100 * 25 / 30)
    # any warning, however small, keeps the score below 100
    assert overall_score([(20, 0.0), (1, 0.2)], has_error=False) == 99


def test_an_error_caps_the_score() -> None:
    assert overall_score([(100, 0.0), (1, 1.0)], has_error=True) == ERROR_CAP
    assert overall_score([(1, 0.0), (1, 1.0), (1, 1.0)], has_error=True) == 33


def test_no_check_ran_gives_no_score() -> None:
    assert overall_score([], has_error=False) is None


def test_exact_shares_are_not_rounded_down_by_float_error() -> None:
    # 100 * (1 - 0.7) / 1 is 29.999999999999996 in floating point
    assert overall_score([(1, 0.7)], has_error=False) == 30
