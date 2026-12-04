# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`RealEvalLog` v1: the trials of a real-arm evaluation (`real-eval.json`; schema `real-eval.schema.json`).

The log is written after every trial, so an interrupted session loses nothing and can be resumed. Loading a
log checks that its trials follow the plan (trial `k` was run in the plan's `k`-th zone) and recomputes the
summary (the success count, the 95% Wilson interval, the zone map and the failure counts), refusing a log
whose stored numbers disagree: an edited number does not load as a better result.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import pairwise
from typing import TYPE_CHECKING, Final, Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from benchtop_core.schema import StrictModel, VersionedModel
from benchtop_core.stats import wilson_interval
from benchtop_real.evaluation.protocol import (
    DEFAULT_TIME_LIMIT,
    FAILURE_CATEGORIES,
    MAT_ID,
    MAX_TRIALS,
    MIN_TRIALS,
    RESET_ID,
    ZONE_IDS,
    FailureCategory,
    Outcome,
)

if TYPE_CHECKING:
    from datetime import datetime

__all__ = [
    "MAX_NOTE",
    "MAX_VIDEO",
    "Protocol",
    "RealEvalLog",
    "RobotRecord",
    "Summary",
    "Trial",
    "ZoneCell",
    "summarise",
]

MAX_NOTE: Final = 500
"""Longest note a trial may carry, in characters."""

MAX_VIDEO: Final = 500
"""Longest video path a trial may carry, in characters."""

_TOLERANCE: Final = 1e-9
_SHA256: Final = r"^[0-9a-f]{64}$"


class RobotRecord(StrictModel):
    """The arm that was evaluated.

    Attributes:
        type: LeRobot's robot type, `so_follower`.
        id: The id the follower was calibrated with (`--robot.id`).
        calibration_sha256: SHA-256 of the follower's calibration file, so the log shows which calibration
            the trials ran with (the same hash as in `calib-check.json`); `null` when it was not given.
        calib_check: The verdict of the calibration check the hash came from, if one was given.
    """

    type: Literal["so_follower"] = "so_follower"
    id: str = Field(min_length=1, max_length=200)
    calibration_sha256: str | None = Field(default=None, pattern=_SHA256)
    calib_check: Literal["pass", "fail"] | None = None


class Protocol(StrictModel):
    """How the trials were run.

    Attributes:
        mat: The grid mat the zones refer to.
        zones: The mat's zones, `A1` … `C3`.
        trials: The planned number of trials.
        seed: Seed of the plan.
        schedule: The planned zone of every trial, in order (`benchtop_real.evaluation.plan_trials`); checked
            to be balanced on load. The stored schedule, not the seed, is what makes a run reproducible.
        reset: The reset procedure every trial started from.
        time_limit: Seconds a trial may run before it counts as a failure.
        task: What the policy had to do, in the person's words (e.g. `pick_place: cube into the bin`).
        policy: Which policy ran (a checkpoint path or Hub id).
    """

    mat: Literal["benchtop-grid-3x3-v1"] = MAT_ID
    zones: list[str] = Field(default_factory=lambda: list(ZONE_IDS))
    trials: int = Field(ge=MIN_TRIALS, le=MAX_TRIALS)
    seed: int = Field(ge=0)
    schedule: list[str]
    reset: Literal["benchtop-reset-v1"] = RESET_ID
    time_limit: float = Field(default=DEFAULT_TIME_LIMIT, gt=0, le=3600)
    task: str = Field(min_length=1, max_length=200)
    policy: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def _schedule_fits(self) -> Self:
        if tuple(self.zones) != ZONE_IDS:
            raise ValueError(f"zones must be {', '.join(ZONE_IDS)} in that order")
        if len(self.schedule) != self.trials:
            raise ValueError(f"the schedule lists {len(self.schedule)} zones for {self.trials} trials")
        unknown = sorted(set(self.schedule) - set(ZONE_IDS))
        if unknown:
            raise ValueError(f"the schedule names zones the mat does not have: {unknown}")
        per_zone, extra = divmod(self.trials, len(ZONE_IDS))
        counts = Counter(self.schedule)
        larger = sum(counts[zone_id] == per_zone + 1 for zone_id in ZONE_IDS)
        if any(counts[zone_id] not in {per_zone, per_zone + 1} for zone_id in ZONE_IDS) or larger != extra:
            raise ValueError(
                f"the schedule is not a balanced plan: {self.trials} trials give every zone {per_zone} "
                f"trials and {extra} zones one more"
            )
        return self


class Trial(StrictModel):
    """One trial: where the object started, how it ended, and the evidence.

    Attributes:
        index: Position in the run, from 1.
        zone: The zone the object started in.
        outcome: `success` when the task's full success condition held at the end without anyone touching
            the arm or the object; otherwise `failure`.
        failure_category: Why it failed; `null` for a success.
        note: What the person saw, if anything.
        video: Path of the trial's video, relative to the log's folder (or absolute); `null` when none.
        recorded: When the outcome was entered.
    """

    index: int = Field(ge=1)
    zone: str
    outcome: Outcome
    failure_category: FailureCategory | None = None
    note: str = Field(default="", max_length=MAX_NOTE)
    video: str | None = Field(default=None, min_length=1, max_length=MAX_VIDEO)
    recorded: AwareDatetime

    @model_validator(mode="after")
    def _category_matches_outcome(self) -> Self:
        if self.outcome == "failure" and self.failure_category is None:
            raise ValueError(f"trial {self.index}: a failure needs a failure_category")
        if self.outcome == "success" and self.failure_category is not None:
            raise ValueError(f"trial {self.index}: a success has no failure_category")
        if self.failure_category == "other" and not self.note.strip():
            raise ValueError(
                f"trial {self.index}: failure category 'other' needs a note saying what happened"
            )
        return self


class ZoneCell(StrictModel):
    """The trials that started in one zone.

    Attributes:
        trials: Trials run in the zone.
        successes: Of those, the successes.
    """

    trials: int = Field(ge=0)
    successes: int = Field(ge=0)

    @property
    def rate(self) -> float | None:
        """The zone's success rate, `None` when it had no trials."""
        return self.successes / self.trials if self.trials else None


class Summary(StrictModel):
    """The trials so far, counted.

    Attributes:
        n: Trials run.
        successes: Successful trials.
        rate: `successes / n`; `null` before the first trial.
        lb95: Lower bound of the 95% Wilson interval of the success rate (what P8's Pass is checked against).
        ub95: Upper bound of the interval.
        zone_map: Zone id → its trials and successes, every zone in order (`A1` … `C3`).
        failure_categories: Failure category → failed trials, in the logger's category order (only those
            that occurred).
    """

    n: int = Field(ge=0)
    successes: int = Field(ge=0)
    rate: float | None = Field(ge=0, le=1)
    lb95: float | None = Field(ge=0, le=1)
    ub95: float | None = Field(ge=0, le=1)
    zone_map: dict[str, ZoneCell]
    failure_categories: dict[FailureCategory, int] = Field(default_factory=dict)


def summarise(trials: list[Trial]) -> Summary:
    """Count trials: successes, the 95% Wilson interval, the zone map and the failure categories."""
    n = len(trials)
    successes = sum(trial.outcome == "success" for trial in trials)
    interval = wilson_interval(successes, n)
    zone_map = {
        zone_id: ZoneCell(
            trials=sum(trial.zone == zone_id for trial in trials),
            successes=sum(trial.zone == zone_id and trial.outcome == "success" for trial in trials),
        )
        for zone_id in ZONE_IDS
    }
    counts = Counter(trial.failure_category for trial in trials if trial.failure_category is not None)
    return Summary(
        n=n,
        successes=successes,
        rate=successes / n if n else None,
        lb95=interval.low if interval.defined else None,
        ub95=interval.high if interval.defined else None,
        zone_map=zone_map,
        failure_categories={
            category: counts[category] for category in FAILURE_CATEGORIES if counts[category]
        },
    )


class RealEvalLog(VersionedModel):
    """A real-arm evaluation: the arm, the protocol, every trial so far and their summary.

    Attributes:
        schema_version: Version of this document's format.
        kind: Always `benchtop-real-eval`.
        created: When the evaluation started (with its time zone).
        updated: When the last trial was entered.
        generator: The `benchtop-real` version that wrote it.
        robot: The evaluated arm.
        protocol: How the trials were run.
        trials: The trials so far, in order.
        summary: The trials, counted (recomputed and checked on load).
    """

    schema_version: Literal[1] = 1
    kind: Literal["benchtop-real-eval"] = "benchtop-real-eval"
    created: AwareDatetime
    updated: AwareDatetime
    generator: str
    robot: RobotRecord
    protocol: Protocol
    trials: list[Trial] = Field(default_factory=list)
    summary: Summary

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len(self.trials) > self.protocol.trials:
            raise ValueError(f"{len(self.trials)} trials recorded, but only {self.protocol.trials} planned")
        for position, trial in enumerate(self.trials, start=1):
            if trial.index != position:
                raise ValueError("trials must be numbered 1, 2, 3 ... in order")
            planned = self.protocol.schedule[position - 1]
            if trial.zone != planned:
                raise ValueError(
                    f"trial {position} ran in zone {trial.zone}, but the plan put it in {planned}"
                )
        if self.updated < self.created:
            raise ValueError("updated is earlier than created")
        times = [self.created, *(trial.recorded for trial in self.trials)]
        if any(later < earlier for earlier, later in pairwise(times)):
            raise ValueError("trial times must not run backwards or precede created")
        if self.trials and self.updated != self.trials[-1].recorded:
            raise ValueError("updated must be the time of the last trial")
        _check_summary(self.summary, summarise(self.trials))
        return self

    @property
    def complete(self) -> bool:
        """Whether every planned trial has been run."""
        return len(self.trials) == self.protocol.trials

    @property
    def next_zone(self) -> str | None:
        """The zone of the next trial, `None` once the run is complete."""
        return None if self.complete else self.protocol.schedule[len(self.trials)]

    @classmethod
    def start(
        cls, *, robot: RobotRecord, protocol: Protocol, generator: str, created: datetime
    ) -> RealEvalLog:
        """A log with no trials yet."""
        return cls(
            created=created,
            updated=created,
            generator=generator,
            robot=robot,
            protocol=protocol,
            summary=summarise([]),
        )

    def with_trial(self, trial: Trial) -> RealEvalLog:
        """This log with one more trial (validated: it must be the next index, in the planned zone)."""
        trials = [*self.trials, trial]
        return RealEvalLog.model_validate(
            self.model_dump() | {"trials": trials, "summary": summarise(trials), "updated": trial.recorded}
        )


def _check_summary(stored: Summary, expected: Summary) -> None:
    """Refuse a stored summary that is not the one the trials give."""
    for name in ("n", "successes", "zone_map", "failure_categories"):
        if getattr(stored, name) != getattr(expected, name):
            raise ValueError(f"summary.{name} does not follow from the trials")
    for name in ("rate", "lb95", "ub95"):
        value, wanted = getattr(stored, name), getattr(expected, name)
        if (value is None) != (wanted is None) or (
            value is not None and not math.isclose(value, wanted, abs_tol=_TOLERANCE)
        ):
            raise ValueError(f"summary.{name} {value!r} does not follow from the trials ({wanted!r})")
    if list(stored.zone_map) != list(ZONE_IDS):
        raise ValueError(f"summary.zone_map must list {', '.join(ZONE_IDS)} in that order")
    if list(stored.failure_categories) != list(expected.failure_categories):
        raise ValueError("summary.failure_categories must follow the category order")
