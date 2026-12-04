# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The trial loop of `benchtop real eval`: ask the person about each planned trial and save after every one.

The logger never talks to the arm: the policy runs in its own program (for example `lerobot-record` with
`--policy.path`), one trial per run, and the person enters what happened. A `Recorder` is the person (the
terminal in `benchtop_lab.real`, or a script in tests); `run_trials` asks it about each remaining trial in the
planned zone and hands every updated log to `save`, so stopping (or a crash) after trial `k` keeps trials
`1 … k` and the next run resumes at `k + 1`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Protocol

from benchtop_real.evaluation.models import Protocol as RunProtocol
from benchtop_real.evaluation.models import RealEvalLog, RobotRecord, Trial
from benchtop_real.evaluation.protocol import (
    DEFAULT_TIME_LIMIT,
    DEFAULT_TRIALS,
    FailureCategory,
    Outcome,
    Zone,
    plan_trials,
    zone,
)

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "DEFAULT_VIDEO_PATTERN",
    "Recorder",
    "TrialEntry",
    "TrialStep",
    "generator",
    "new_log",
    "now",
    "run_trials",
    "video_path",
]

DEFAULT_VIDEO_PATTERN = "videos/trial-{index:02d}.mp4"
"""Where each trial's video is expected by default, relative to the log's folder."""


@dataclass(frozen=True, slots=True)
class TrialStep:
    """What the person is asked about one trial.

    Attributes:
        index: The trial's number, from 1.
        total: Planned trials.
        zone: Where to place the object.
        successes: Successes among the trials before this one.
        video: The suggested video path (`None` when no pattern was given).
        time_limit: Seconds the trial may run.
    """

    index: int
    total: int
    zone: Zone
    successes: int
    video: str | None
    time_limit: float


@dataclass(frozen=True, slots=True)
class TrialEntry:
    """What the person entered for one trial.

    Attributes:
        outcome: `success` or `failure`.
        failure_category: Why it failed (`None` for a success).
        note: What they saw, if anything.
        video: The trial's video path, if any.
    """

    outcome: Outcome
    failure_category: FailureCategory | None = None
    note: str = ""
    video: str | None = None


class Recorder(Protocol):
    """The person entering outcomes (the terminal, or a script in tests)."""

    def trial(self, step: TrialStep) -> TrialEntry | None:
        """Ask about one trial; `None` stops the run (the trials so far stay saved)."""
        ...


def now() -> datetime:
    """The current time with the local time zone."""
    return datetime.now().astimezone()


def generator() -> str:
    """`benchtop-real <version>`, the log's `generator`."""
    try:
        return f"benchtop-real {version('benchtop-real')}"
    except PackageNotFoundError:  # pragma: no cover  (always installed in the workspace)
        return "benchtop-real (unknown version)"


def video_path(pattern: str | None, index: int) -> str | None:
    """The suggested video path of a trial: `pattern` with `{index}` filled in, or `None` without one.

    Raises:
        ValueError: If the pattern has a field other than `{index}` (with an optional format, `{index:02d}`).
    """
    if pattern is None:
        return None
    try:
        return pattern.format(index=index)
    except (KeyError, IndexError, ValueError, AttributeError) as error:
        msg = f"the video pattern {pattern!r} may only use {{index}}, e.g. videos/trial-{{index:02d}}.mp4"
        raise ValueError(msg) from error


def new_log(
    *,
    robot: RobotRecord,
    task: str,
    policy: str,
    trials: int = DEFAULT_TRIALS,
    seed: int = 0,
    time_limit: float = DEFAULT_TIME_LIMIT,
    created: datetime | None = None,
) -> RealEvalLog:
    """Start a log: the robot, the protocol with its planned zones, and no trials yet.

    Raises:
        ValueError: If `trials` or `seed` is out of range (see `plan_trials`).
    """
    protocol = RunProtocol(
        trials=trials,
        seed=seed,
        schedule=list(plan_trials(trials, seed)),
        time_limit=time_limit,
        task=task,
        policy=policy,
    )
    return RealEvalLog.start(robot=robot, protocol=protocol, generator=generator(), created=created or now())


def run_trials(
    log: RealEvalLog,
    recorder: Recorder,
    save: Callable[[RealEvalLog], None],
    *,
    video_pattern: str | None = DEFAULT_VIDEO_PATTERN,
    clock: Callable[[], datetime] = now,
) -> RealEvalLog:
    """Ask about every remaining trial, saving the log after each.

    Args:
        log: The log so far (new, or loaded to resume).
        recorder: The person.
        save: Called with the updated log after every trial.
        video_pattern: Suggested video path per trial (`{index}` is the trial's number), or `None`.
        clock: The time each outcome is stamped with.

    Returns:
        The log after the last trial entered: complete, or stopped early by the recorder.
    """
    while (zone_id := log.next_zone) is not None:
        index = len(log.trials) + 1
        step = TrialStep(
            index=index,
            total=log.protocol.trials,
            zone=zone(zone_id),
            successes=log.summary.successes,
            video=video_path(video_pattern, index),
            time_limit=log.protocol.time_limit,
        )
        entry = recorder.trial(step)
        if entry is None:
            break
        trial = Trial(
            index=index,
            zone=zone_id,
            outcome=entry.outcome,
            failure_category=entry.failure_category,
            note=entry.note.strip(),
            video=entry.video,
            recorded=max(clock(), log.updated),
        )
        log = log.with_trial(trial)
        save(log)
    return log
