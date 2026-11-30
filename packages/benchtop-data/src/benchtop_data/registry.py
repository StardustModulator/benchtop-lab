# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The check registry and the runner that turns a dataset into a `DoctorReport`.

A check is a subclass of `Check` with an id (`D1`), a title, a weight and a pure `run` method. Registering it
in a `CheckRegistry` (the default one is `REGISTRY`, used by `diagnose`) makes it part of every report.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from importlib.metadata import version
from typing import ClassVar, Final

from benchtop_core.errors import BenchtopError
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset
from benchtop_data.models import CHECK_ID, CheckOutcome, DoctorReport, Finding, check_number
from benchtop_data.scoring import (
    CheckStatus,
    Severity,
    check_penalty,
    finding_penalty,
    overall_score,
    status_for,
)

__all__ = ["DOCS_URL", "REGISTRY", "Check", "CheckRegistry", "run_checks"]

DOCS_URL: Final = "https://stardustmodulator.github.io/benchtop-lab/reference/dataset-doctor/"
"""The page that explains every check; each check has an anchor (`#d1`, `#d2`, ...)."""


class Check(ABC):
    """Base class of a doctor check.

    Subclasses set the class attributes and implement `run`; they keep no state between runs.

    Attributes:
        id: Identifier from PLAN §8, e.g. `D1`.
        title: Short name, e.g. `Schema and features`.
        catches: One line saying what problems the check catches.
        weight: The check's share of the score, relative to the other checks.
    """

    id: ClassVar[str]
    title: ClassVar[str]
    catches: ClassVar[str]
    weight: ClassVar[int]

    @property
    def docs_url(self) -> str:
        """Link to this check's section of the dataset-doctor reference page."""
        return f"{DOCS_URL}#{self.id.lower()}"

    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        """Return why the check cannot run on this dataset, or `None` when it can (the default)."""
        return None

    @abstractmethod
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        """Examine the dataset. Pure: reads the dataset, returns findings, changes nothing.

        Args:
            dataset: The dataset.
            config: Thresholds.

        Returns:
            The findings, in any order; an empty list when everything is fine.
        """

    def finding(
        self,
        dataset: DoctorDataset,
        severity: Severity,
        title: str,
        *,
        detail: str,
        fix: str,
        episodes: Iterable[int] = (),
    ) -> Finding:
        """Build a finding of this check, with its penalty derived from the episodes it affects.

        Args:
            dataset: The dataset (its episode count sets the extent).
            severity: How serious it is.
            title: One line saying what is wrong.
            detail: The evidence.
            fix: What to do about it.
            episodes: Affected episode indices; empty for a dataset-wide finding.

        Returns:
            The finding.
        """
        affected = tuple(sorted(set(episodes)))
        total = len(dataset.episodes)
        extent = min(1.0, len(affected) / total) if affected and total else 1.0
        return Finding(
            check_id=self.id,
            severity=severity,
            title=title,
            detail=detail,
            episodes=affected,
            fix=fix,
            docs_url=self.docs_url,
            penalty=finding_penalty(severity, extent),
        )


class CheckRegistry:
    """An ordered set of checks, at most one per id.

    Examples:
        >>> from benchtop_data import REGISTRY
        >>> [check.id for check in REGISTRY][:3]
        ['D1', 'D2', 'D3']
    """

    def __init__(self, checks: Iterable[Check] = ()) -> None:
        self._checks: dict[str, Check] = {}
        for check in checks:
            self.add(check)

    def add(self, check: Check) -> Check:
        """Add a check.

        Args:
            check: The check.

        Returns:
            The same check.

        Raises:
            ValueError: If its id is malformed or already registered, or its weight is not a positive integer.
        """
        if not isinstance(getattr(check, "id", None), str) or not CHECK_ID.fullmatch(check.id):
            msg = f"{type(check).__name__}.id must look like D1 to D99, got {getattr(check, 'id', None)!r}"
            raise ValueError(msg)
        if check.id in self._checks:
            msg = f"check {check.id} is already registered ({type(self._checks[check.id]).__name__})"
            raise ValueError(msg)
        weight: object = check.weight
        if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
            msg = f"{check.id}.weight must be a positive integer, got {check.weight!r}"
            raise ValueError(msg)
        self._checks[check.id] = check
        self._checks = dict(sorted(self._checks.items(), key=lambda item: check_number(item[0])))
        return check

    def __iter__(self) -> Iterator[Check]:
        return iter(self._checks.values())

    def __len__(self) -> int:
        return len(self._checks)

    def __contains__(self, check_id: object) -> bool:
        return check_id in self._checks

    def __getitem__(self, check_id: str) -> Check:
        return self._checks[check_id]

    @property
    def ids(self) -> tuple[str, ...]:
        """Registered ids, in check order."""
        return tuple(self._checks)

    def select(self, only: Sequence[str] | None = None, skip: Sequence[str] = ()) -> list[Check]:
        """Choose checks by id.

        Args:
            only: Run only these checks (default: all).
            skip: Leave these checks out.

        Returns:
            The chosen checks, in check order.

        Raises:
            BenchtopError: If an id is not registered, or nothing is left to run.
        """
        wanted = [identifier.strip().upper() for identifier in (only or ())]
        unwanted = [identifier.strip().upper() for identifier in skip]
        unknown = sorted({*wanted, *unwanted} - set(self._checks), key=lambda i: (len(i), i))
        if unknown:
            raise BenchtopError(
                f"Unknown dataset {'check' if len(unknown) == 1 else 'checks'} {', '.join(unknown)}.",
                cause="a typo, or a check that is not implemented in this version.",
                fix=f"use one of {', '.join(self._checks)}.",
            )
        chosen = [check for check in self if (not wanted or check.id in wanted) and check.id not in unwanted]
        if not chosen:
            raise BenchtopError(
                "No dataset checks are left to run.",
                cause="every selected check is also skipped.",
                fix="remove a check from the skip list.",
            )
        return chosen


REGISTRY: Final = CheckRegistry()
"""The default checks, D1 onwards (filled in by `benchtop_data.checks`)."""


def run_checks(
    dataset: DoctorDataset,
    *,
    config: DoctorConfig | None = None,
    registry: CheckRegistry | None = None,
    only: Sequence[str] | None = None,
    skip: Sequence[str] = (),
) -> DoctorReport:
    """Run checks on a dataset and build the report.

    Args:
        dataset: The dataset.
        config: Thresholds (defaults: `DoctorConfig()`).
        registry: The checks to choose from (default: `REGISTRY`).
        only: Run only these check ids.
        skip: Leave these check ids out.

    Returns:
        The report, with its score.

    Raises:
        BenchtopError: If a check id is unknown.
    """
    config = config or DoctorConfig()
    outcomes: list[CheckOutcome] = []
    findings: list[Finding] = []
    for check in (registry or REGISTRY).select(only, skip):
        reason = check.skip_reason(dataset, config)
        if reason is not None:
            outcomes.append(
                CheckOutcome(
                    check_id=check.id,
                    title=check.title,
                    weight=check.weight,
                    status=CheckStatus.SKIPPED,
                    skipped_reason=reason,
                )
            )
            continue
        own = sorted(check.run(dataset, config), key=lambda f: f.severity.rank)
        outcomes.append(
            CheckOutcome(
                check_id=check.id,
                title=check.title,
                weight=check.weight,
                status=status_for(f.severity for f in own),
                penalty=check_penalty(f.penalty for f in own),
            )
        )
        findings.extend(own)
    has_error = any(finding.severity is Severity.ERROR for finding in findings)
    return DoctorReport(
        generator=f"benchtop-data {version('benchtop-data')}",
        dataset=dataset.summary(),
        config=config,
        score=overall_score(
            ((o.weight, o.penalty) for o in outcomes if o.status is not CheckStatus.SKIPPED),
            has_error=has_error,
        ),
        checks=tuple(outcomes),
        findings=tuple(findings),
    )
