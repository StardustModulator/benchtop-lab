# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""How findings become a 0 to 100 score (ADR-018). Pure functions, shared by the runner and the report model.

The score starts at 100. Each check that ran owns a share of it proportional to its `weight`, and loses a
fraction of that share, its *penalty*, decided by its findings as a whole:

- any **error** costs the whole share: the data are wrong and a policy trained on them inherits the problem;
- otherwise any **warning** costs `0.2 + 0.8 × extent`, where `extent` is the fraction of episodes named by
  at least one of the check's warnings. One odd episode costs a little, a habit costs a lot, and a
  dataset-wide warning (one that names no episodes) costs the floor. Splitting a problem into several
  findings, or reporting an episode twice, changes nothing;
- **infos** cost nothing.

The score is rounded down, so 100 means no warning or error at all, and any error caps the score at
`ERROR_CAP`: a dataset with an error is never "mostly fine".
"""

import math
from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Final

__all__ = [
    "ERROR_CAP",
    "WARNING_FLOOR",
    "CheckStatus",
    "Severity",
    "check_penalty",
    "overall_score",
    "status_for",
]

ERROR_CAP: Final = 50
"""The highest score a dataset with at least one error finding can get."""

WARNING_FLOOR: Final = 0.2
"""The smallest penalty of a check with a warning (a dataset-wide warning, or one episode of very many)."""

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


def check_penalty(findings: Iterable[tuple[Severity, Sequence[int]]], n_episodes: int) -> float:
    """Return the fraction of its share a check loses, from its findings.

    Args:
        findings: `(severity, episodes)` of each of the check's findings; `episodes` is empty for a
            dataset-wide finding.
        n_episodes: Number of episodes in the dataset.

    Returns:
        1 with any error; otherwise `WARNING_FLOOR + (1 - WARNING_FLOOR) × extent` with any warning, where
        `extent` is the share of episodes named by at least one warning (at most 1); otherwise 0.
    """
    warned: set[int] = set()
    any_warning = False
    for severity, episodes in findings:
        if severity is Severity.ERROR:
            return 1.0
        if severity is Severity.WARNING:
            any_warning = True
            warned.update(episodes)
    if not any_warning:
        return 0.0
    extent = min(1.0, len(warned) / n_episodes) if n_episodes > 0 else 0.0
    return WARNING_FLOOR + (1.0 - WARNING_FLOOR) * extent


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
