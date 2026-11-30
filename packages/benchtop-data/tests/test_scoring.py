# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scoring rules (ADR-018): penalties per finding, per check, and the 0 to 100 score."""

import math

import pytest

from benchtop_data.scoring import (
    ERROR_CAP,
    WARNING_FLOOR,
    CheckStatus,
    Severity,
    check_penalty,
    finding_penalty,
    overall_score,
    status_for,
)


def test_finding_penalties() -> None:
    assert finding_penalty(Severity.ERROR, 0.0) == 1.0
    assert finding_penalty(Severity.ERROR, 0.5) == 1.0
    assert finding_penalty(Severity.INFO, 1.0) == 0.0
    assert finding_penalty(Severity.WARNING, 0.0) == WARNING_FLOOR
    assert finding_penalty(Severity.WARNING, 1.0) == 1.0
    assert finding_penalty(Severity.WARNING, 0.5) == pytest.approx(0.6)


@pytest.mark.parametrize("extent", [-0.01, 1.01, math.nan, math.inf])
def test_extent_must_be_a_fraction(extent: float) -> None:
    with pytest.raises(ValueError, match="fraction of episodes"):
        finding_penalty(Severity.WARNING, extent)


def test_check_penalty_is_capped_at_the_whole_share() -> None:
    assert check_penalty([]) == 0.0
    assert check_penalty([0.2, 0.3]) == pytest.approx(0.5)
    assert check_penalty([1.0, 0.2]) == 1.0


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
