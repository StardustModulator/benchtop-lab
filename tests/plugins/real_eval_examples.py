# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic real-evaluation logs for the tests (fixed times, a scripted recorder)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from benchtop_real.evaluation import RealEvalLog, RobotRecord, TrialEntry, TrialStep, new_log, run_trials

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

START = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)
SHA = "ab" * 32


def ticking(start: datetime = START, step: timedelta = timedelta(minutes=2)) -> Callable[[], datetime]:
    """A clock that moves forward by `step` on every call."""
    times: Iterator[datetime] = (start + step * k for k in range(1, 10_000))
    return lambda: next(times)


@dataclass
class ScriptedRecorder:
    """Answers trials from a list of entries; `None` (or running out) stops."""

    entries: Sequence[TrialEntry | None]
    steps: list[TrialStep] = field(default_factory=list)

    def trial(self, step: TrialStep) -> TrialEntry | None:
        self.steps.append(step)
        k = len(self.steps) - 1
        return self.entries[k] if k < len(self.entries) else None


def entry(outcome: str, category: str | None = None, note: str = "", video: str | None = None) -> TrialEntry:
    return TrialEntry(outcome=outcome, failure_category=category, note=note, video=video)  # type: ignore[arg-type]


def example_log(entries: Sequence[TrialEntry | None] | None = None, *, trials: int = 20) -> RealEvalLog:
    """The worked example: 20 trials, seed 0; zone C3 fails twice and 15 of 20 succeed."""
    log = new_log(
        robot=RobotRecord(id="my_follower", calibration_sha256=SHA, calib_check="pass"),
        task="pick_place: cube into the bin",
        policy="outputs/train/act_so101/checkpoints/last/pretrained_model",
        trials=trials,
        seed=0,
        created=START,
    )
    if entries is None:
        seen: dict[str, int] = {}
        entries = [_example_entry(zone, k, seen) for k, zone in enumerate(log.protocol.schedule, start=1)]
    return run_trials(log, ScriptedRecorder(entries), lambda _: None, clock=ticking())


_FAILURES = {
    "C3": ("missed_grasp", "Closed early; the cube was at the far edge."),
    "C1": ("unstable_grasp", ""),
    "A1": ("collision", "Wrist hit the bin rim."),
    "B1": ("dropped_in_transport", ""),
}


def _example_entry(zone: str, index: int, seen: dict[str, int]) -> TrialEntry:
    video = f"videos/trial-{index:02d}.mp4"
    failure = _FAILURES.get(zone)
    earlier = seen.get(zone, 0)
    seen[zone] = earlier + 1
    # C3 fails every time; C1, A1 and B1 fail their first trial only.
    if failure is not None and (zone == "C3" or earlier == 0):
        return entry("failure", failure[0], failure[1], video)
    return entry("success", video=video)
