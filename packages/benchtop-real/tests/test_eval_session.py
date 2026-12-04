# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The trial loop: one question per planned trial, a save after every one, stop and resume."""

from __future__ import annotations

from datetime import timedelta

import pytest
from real_eval_examples import START, ScriptedRecorder, entry, ticking

from benchtop_real.evaluation import RealEvalLog, RobotRecord, new_log, run_trials, video_path


def _log(trials: int = 9) -> RealEvalLog:
    return new_log(robot=RobotRecord(id="f"), task="reach", policy="p", trials=trials, seed=3, created=START)


def test_every_trial_is_asked_in_the_planned_zone_and_saved() -> None:
    log = _log()
    saved: list[RealEvalLog] = []
    recorder = ScriptedRecorder([entry("success")] * 5 + [entry("failure", "jitter")] * 4)
    final = run_trials(log, recorder, saved.append, clock=ticking())
    assert [step.zone.id for step in recorder.steps] == log.protocol.schedule
    assert [step.index for step in recorder.steps] == list(range(1, 10))
    assert [step.successes for step in recorder.steps] == [0, 1, 2, 3, 4, 5, 5, 5, 5]
    assert all(step.total == 9 and step.time_limit == 60 for step in recorder.steps)
    assert [len(item.trials) for item in saved] == list(range(1, 10)), "saved after every trial"
    assert final == saved[-1]
    assert final.complete
    assert final.summary.successes == 5
    assert final.summary.failure_categories == {"jitter": 4}


def test_stopping_keeps_the_trials_so_far_and_resuming_continues() -> None:
    saved: list[RealEvalLog] = []
    first = run_trials(_log(), ScriptedRecorder([entry("success"), entry("success"), None]), saved.append)
    assert len(first.trials) == 2
    assert not first.complete
    assert first.next_zone == first.protocol.schedule[2]
    recorder = ScriptedRecorder([entry("failure", "other", "  cube rolled  ")] * 7)
    second = run_trials(first, recorder, saved.append)
    assert recorder.steps[0].index == 3
    assert recorder.steps[0].successes == 2
    assert second.complete
    assert second.trials[:2] == first.trials
    assert second.trials[2].note == "cube rolled", "notes are stripped"


def test_a_complete_log_asks_nothing() -> None:
    complete = run_trials(_log(), ScriptedRecorder([entry("success")] * 9), lambda _: None)
    recorder = ScriptedRecorder([entry("success")])
    assert run_trials(complete, recorder, lambda _: None) == complete
    assert recorder.steps == []


def test_video_paths_follow_the_pattern() -> None:
    recorder = ScriptedRecorder([entry("success")] * 9)
    run_trials(_log(), recorder, lambda _: None, video_pattern="clips/run-{index:03d}.webm")
    assert recorder.steps[0].video == "clips/run-001.webm"
    recorder = ScriptedRecorder([None])
    run_trials(_log(), recorder, lambda _: None, video_pattern=None)
    assert recorder.steps[0].video is None
    assert video_path("v/{index}.mp4", 12) == "v/12.mp4"


@pytest.mark.parametrize("pattern", ["{trial}.mp4", "{0}.mp4", "{index:q}.mp4", "{index"])
def test_video_patterns_with_other_fields_are_refused(pattern: str) -> None:
    with pytest.raises(ValueError, match="only use"):
        video_path(pattern, 1)


def test_times_never_run_backwards() -> None:
    log = _log()
    backwards = ticking(START - timedelta(days=1))
    final = run_trials(log, ScriptedRecorder([entry("success")] * 9), lambda _: None, clock=backwards)
    times = [trial.recorded for trial in final.trials]
    assert times == sorted(times)
    assert times[0] >= log.created
