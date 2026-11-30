# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor report (`DoctorReport`, ARCHITECTURE §5.3) and its records.

A report is checked for internal consistency when it is created or loaded (ADR-018): every finding belongs to
a check that ran, each check's status and penalty follow from its findings, and the score follows from the
checks, so a hand-edited report cannot claim a score its findings do not support.
"""

import math
import re
from typing import Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from benchtop_core.schema import Location, StrictModel, VersionedModel, raise_problems
from benchtop_data.config import DoctorConfig
from benchtop_data.scoring import (
    CheckStatus,
    Severity,
    check_penalty,
    finding_penalty,
    overall_score,
    status_for,
)

__all__ = [
    "CHECK_ID",
    "CheckOutcome",
    "DatasetSummary",
    "DoctorReport",
    "FeatureSummary",
    "Finding",
    "Plot",
]

CHECK_ID: Final = re.compile(r"D[1-9][0-9]?")
"""Check identifiers: `D1` to `D99`, without leading zeros."""

_TOLERANCE: Final = 1e-9


def check_number(check_id: str) -> int:
    """`D12` → 12, for ordering checks numerically rather than as text."""
    return int(check_id[1:])


class FeatureSummary(StrictModel):
    """One feature declared in `meta/info.json`.

    Attributes:
        name: Feature name, e.g. `observation.state`.
        dtype: `float32`, `int64`, `video`, ...
        shape: Shape of one value.
        names: Component names for a flat list of names (e.g. the six joint names), otherwise `null`.
    """

    name: str = Field(min_length=1)
    dtype: str = Field(min_length=1)
    shape: tuple[int, ...]
    names: tuple[str, ...] | None = None


class DatasetSummary(StrictModel):
    """Which dataset was examined.

    Attributes:
        repo_id: Hugging Face Hub dataset id, when the dataset came from the Hub.
        path: Local dataset folder, when the dataset was read from disk. Exactly one of `repo_id` and `path`
            is set.
        codebase_version: LeRobotDataset format version, e.g. `v3.0`.
        fps: Frame rate recorded in the metadata.
        robot_type: `robot_type` from the metadata, or `null` when it is missing.
        n_episodes: Episodes found in the data files.
        n_frames: Frames found in the data files.
        features: Every declared feature, in the dataset's column order.
    """

    repo_id: str | None = None
    path: str | None = None
    codebase_version: str
    fps: float
    robot_type: str | None
    n_episodes: int = Field(ge=0)
    n_frames: int = Field(ge=0)
    features: tuple[FeatureSummary, ...]

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        if (self.repo_id is None) == (self.path is None):
            raise ValueError("set exactly one of repo_id (a Hub dataset) and path (a local folder)")
        return self


class Finding(StrictModel):
    """One problem (or remark) found by a check.

    Attributes:
        check_id: The check that found it, e.g. `D2`.
        severity: `error`, `warning` or `info`.
        title: One line saying what is wrong.
        detail: The evidence: which values, how many, where.
        episodes: Affected episode indices, sorted; empty for a dataset-wide finding.
        fix: What to do about it.
        docs_url: Where the check is explained.
        penalty: Fraction of the check's share of the score this finding costs (see `benchtop_data.scoring`).
    """

    check_id: str = Field(pattern=CHECK_ID.pattern)
    severity: Severity
    title: str = Field(min_length=1)
    detail: str
    episodes: tuple[int, ...] = ()
    fix: str = Field(min_length=1)
    docs_url: str = Field(min_length=1)
    penalty: float = Field(ge=0, le=1)

    @field_validator("episodes")
    @classmethod
    def _sorted_episodes(cls, episodes: tuple[int, ...]) -> tuple[int, ...]:
        if any(index < 0 for index in episodes) or list(episodes) != sorted(set(episodes)):
            raise ValueError("episodes must be distinct non-negative indices in increasing order")
        return episodes

    @model_validator(mode="after")
    def _penalty_follows_severity(self) -> Self:
        if self.severity is Severity.ERROR and self.penalty != 1.0:
            raise ValueError("an error finding costs its check's whole share: penalty must be 1")
        if self.severity is Severity.INFO and self.penalty != 0.0:
            raise ValueError("an info finding costs nothing: penalty must be 0")
        if self.severity is Severity.WARNING and not finding_penalty(Severity.WARNING, 0.0) <= self.penalty:
            raise ValueError(
                f"a warning costs at least {finding_penalty(Severity.WARNING, 0.0)} of its check's share"
            )
        return self


class CheckOutcome(StrictModel):
    """What one check did.

    Attributes:
        check_id: Check identifier, e.g. `D1`.
        title: Check name, e.g. `Schema and features`.
        weight: The check's share of the score, relative to the other checks that ran.
        status: `passed`, `warned`, `failed` or `skipped`.
        penalty: Fraction of the share lost: the sum of the findings' penalties, at most 1 (0 when skipped).
        skipped_reason: Why the check did not run; set exactly when `status` is `skipped`.
    """

    check_id: str = Field(pattern=CHECK_ID.pattern)
    title: str = Field(min_length=1)
    weight: int = Field(gt=0)
    status: CheckStatus
    penalty: float = Field(default=0.0, ge=0, le=1)
    skipped_reason: str | None = None

    @model_validator(mode="after")
    def _reason_iff_skipped(self) -> Self:
        skipped = self.status is CheckStatus.SKIPPED
        if skipped != (self.skipped_reason is not None):
            raise ValueError("skipped_reason is required for a skipped check and only allowed for one")
        if skipped and self.penalty != 0.0:
            raise ValueError("a skipped check has no penalty")
        return self


class Plot(StrictModel):
    """A figure attached to the report.

    Attributes:
        check_id: The check the figure illustrates.
        title: Figure title.
        path: File path relative to the report.
        alt: Text alternative describing what the figure shows.
    """

    check_id: str = Field(pattern=CHECK_ID.pattern)
    title: str = Field(min_length=1)
    path: str = Field(min_length=1)
    alt: str = Field(min_length=1)


class DoctorReport(VersionedModel):
    """The dataset doctor's verdict on one dataset (`doctor-report.json`).

    Attributes:
        schema_version: Version of this format.
        generator: The package and version that wrote the report, e.g. `benchtop-data 0.1.0`.
        dataset: Which dataset was examined.
        config: The thresholds the checks used.
        score: 0 to 100 (see `benchtop_data.scoring`); `null` only when no check ran.
        checks: Every check that was asked for, in check order, including skipped ones.
        findings: Every finding, ordered by check, then severity (errors first).
        plots: Figures that illustrate findings.
    """

    schema_version: Literal[1] = 1
    generator: str = Field(min_length=1)
    dataset: DatasetSummary
    config: DoctorConfig = DoctorConfig()
    score: int | None = Field(ge=0, le=100)
    checks: tuple[CheckOutcome, ...] = Field(min_length=1)
    findings: tuple[Finding, ...] = ()
    plots: tuple[Plot, ...] = ()

    @property
    def has_errors(self) -> bool:
        """Whether any finding is an error (the dataset should not be used until it is fixed)."""
        return any(finding.severity is Severity.ERROR for finding in self.findings)

    def counts(self) -> dict[Severity, int]:
        """Number of findings of each severity."""
        return {severity: sum(f.severity is severity for f in self.findings) for severity in Severity}

    def findings_for(self, check_id: str) -> tuple[Finding, ...]:
        """The findings of one check."""
        return tuple(finding for finding in self.findings if finding.check_id == check_id)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        problems = [*self._check_list_problems(), *self._finding_problems(), *self._outcome_problems()]
        if not problems:
            expected = overall_score(
                ((c.weight, c.penalty) for c in self.checks if c.status is not CheckStatus.SKIPPED),
                has_error=self.has_errors,
            )
            if self.score != expected:
                problems.append((("score",), f"is {self.score}, but the checks give {expected}"))
        raise_problems(problems)
        return self

    def _check_list_problems(self) -> list[tuple[Location, str]]:
        problems: list[tuple[Location, str]] = []
        ids = [check.check_id for check in self.checks]
        if len(set(ids)) != len(ids):
            problems.append((("checks",), f"each check may appear once; got {ids}"))
        if ids != sorted(ids, key=check_number):
            problems.append((("checks",), f"checks must be in check order; got {ids}"))
        if not {plot.check_id for plot in self.plots} <= set(ids):
            problems.append((("plots",), "every plot must illustrate a check in checks"))
        return problems

    def _finding_problems(self) -> list[tuple[Location, str]]:
        problems: list[tuple[Location, str]] = []
        outcomes = {check.check_id: check for check in self.checks}
        for position, finding in enumerate(self.findings):
            outcome = outcomes.get(finding.check_id)
            if outcome is None:
                problems.append((("findings", position, "check_id"), f"{finding.check_id} is not in checks"))
            elif outcome.status is CheckStatus.SKIPPED:
                message = f"{finding.check_id} was skipped, so it has no findings"
                problems.append((("findings", position, "check_id"), message))
        order = [(check_number(f.check_id), f.severity.rank) for f in self.findings]
        if order != sorted(order):
            message = "findings must be ordered by check, then severity (errors first)"
            problems.append((("findings",), message))
        return problems

    def _outcome_problems(self) -> list[tuple[Location, str]]:
        problems: list[tuple[Location, str]] = []
        for position, check in enumerate(self.checks):
            if check.status is CheckStatus.SKIPPED:
                continue
            own = self.findings_for(check.check_id)
            expected_status = status_for(f.severity for f in own)
            if check.status is not expected_status:
                message = f"is {check.status}, but its findings make it {expected_status}"
                problems.append((("checks", position, "status"), message))
            expected_penalty = check_penalty(f.penalty for f in own)
            if not math.isclose(check.penalty, expected_penalty, abs_tol=_TOLERANCE):
                message = f"is {check.penalty}, but its findings add up to {expected_penalty}"
                problems.append((("checks", position, "penalty"), message))
        return problems
