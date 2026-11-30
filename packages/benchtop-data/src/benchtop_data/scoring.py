# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""How findings become a 0 to 100 score (ADR-018). Pure functions, shared by the runner and the report model.

The score starts at 100. Each check that ran owns a share of it proportional to its `weight`. A finding costs
part of its check's share (its `penalty`, a fraction from 0 to 1):

- an **error** costs the whole share: the data are wrong and a policy trained on them inherits the problem;
- a **warning** costs `0.2 + 0.8 × extent`, where `extent` is the fraction of episodes it affects (1 for a
  dataset-wide warning), so one odd episode costs a little and a habit costs a lot;
- an **info** costs nothing.

A check never loses more than its share. The score is rounded down, so 100 means no warning or error at all,
and any error caps the score at `ERROR_CAP`: a dataset with an error is never "mostly fine".
"""

import math
from collections.abc import Iterable
from enum import StrEnum
from typing import Final

__all__ = [
    "ERROR_CAP",
    "WARNING_FLOOR",
    "CheckStatus",
    "Severity",
    "check_penalty",
    "finding_penalty",
    "overall_score",
    "status_for",
]

ERROR_CAP: Final = 50
"""The highest score a dataset with at least one error finding can get."""

WARNING_FLOOR: Final = 0.2
"""The smallest penalty of a warning (one affected episode in a very large dataset)."""

_TOLERANCE: Final = 1e-9


class Severity(StrEnum):
    """How serious a finding is.

    Attributes:
        ERROR: The data are wrong or unusable as they are; fix before training.
        WARNING: Likely to hurt training or evaluation; look before training.
        INFO: Worth knowing; costs no points.
    """

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    @property
    def rank(self) -> int:
        """0 for errors, 1 for warnings, 2 for infos (sort order: most serious first)."""
        return (Severity.ERROR, Severity.WARNING, Severity.INFO).index(self)


class CheckStatus(StrEnum):
    """The outcome of one check.

    Attributes:
        PASSED: Ran and found no warning or error (infos are allowed).
        WARNED: Ran and found at least one warning, no error.
        FAILED: Ran and found at least one error.
        SKIPPED: Did not run (not applicable, or the data it needs are missing); does not count in the score.
    """

    PASSED = "passed"
    WARNED = "warned"
    FAILED = "failed"
    SKIPPED = "skipped"


def finding_penalty(severity: Severity, extent: float) -> float:
    """Return the fraction of its check's share that a finding costs.

    Args:
        severity: The finding's severity.
        extent: Fraction of episodes affected, in `[0, 1]`; 1 for a dataset-wide finding.

    Returns:
        1 for an error, `WARNING_FLOOR + (1 - WARNING_FLOOR) * extent` for a warning, 0 for an info.

    Raises:
        ValueError: If `extent` is outside `[0, 1]`.
    """
    if not 0.0 <= extent <= 1.0 or math.isnan(extent):
        msg = f"extent must be a fraction of episodes in [0, 1], got {extent}"
        raise ValueError(msg)
    if severity is Severity.ERROR:
        return 1.0
    if severity is Severity.WARNING:
        return WARNING_FLOOR + (1.0 - WARNING_FLOOR) * extent
    return 0.0


def check_penalty(penalties: Iterable[float]) -> float:
    """Combine the penalties of one check's findings: their sum, capped at the whole share (1)."""
    return min(1.0, math.fsum(penalties))


def status_for(severities: Iterable[Severity]) -> CheckStatus:
    """Return the status of a check that ran and produced findings of these severities."""
    found = set(severities)
    if Severity.ERROR in found:
        return CheckStatus.FAILED
    if Severity.WARNING in found:
        return CheckStatus.WARNED
    return CheckStatus.PASSED


def overall_score(shares: Iterable[tuple[int, float]], *, has_error: bool) -> int | None:
    """Return the dataset score.

    Args:
        shares: `(weight, penalty)` of every check that ran (skipped checks are left out).
        has_error: Whether any finding is an error.

    Returns:
        `floor(100 × Σ weight × (1 − penalty) / Σ weight)`, capped at `ERROR_CAP` when `has_error`;
        `None` when no check ran.
    """
    pairs = list(shares)
    total = sum(weight for weight, _ in pairs)
    if total == 0:
        return None
    kept = math.fsum(weight * (1.0 - penalty) for weight, penalty in pairs)
    score = math.floor(100.0 * kept / total + _TOLERANCE)
    return min(score, ERROR_CAP) if has_error else score
