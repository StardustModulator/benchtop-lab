# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""SuiteRunner options: the default worker count and arguments refused before anything runs."""

from __future__ import annotations

import os

import pytest

import benchtop_grade.runner as runner_module
from benchtop_grade.adapters import CallableAdapter
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import Suite
from benchtop_grade.runner import SuiteRunner, default_worker_count

SALT = "p3-2026"


def _no_process_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(os, "process_cpu_count", raising=False)


def test_the_process_cpu_count_wins_when_python_has_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0}, raising=False)
    assert default_worker_count() == 7


@pytest.mark.parametrize("bad", [None, 0])
def test_an_unusable_process_count_falls_back_to_the_affinity_mask(
    monkeypatch: pytest.MonkeyPatch, bad: object
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: bad, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    assert default_worker_count() == 3


def test_an_affinity_error_falls_back_to_the_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_process_count(monkeypatch)

    def denied(pid: int) -> set[int]:
        raise OSError("not permitted")

    monkeypatch.setattr(os, "sched_getaffinity", denied, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert default_worker_count() == 5


def test_no_cpu_information_assumes_two_processors(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_process_count(monkeypatch)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert runner_module._usable_cpus() == 2
    assert default_worker_count() == 1


def test_a_single_processor_still_gets_one_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: 1, raising=False)
    assert default_worker_count() == 1


def test_the_runner_refuses_an_env_config_of_the_wrong_type() -> None:
    with pytest.raises(SuiteRunnerError, match="env_config must be an EnvConfig, got dict"):
        SuiteRunner(SALT, env_config={"cameras": ()}, progress=False)  # type: ignore[arg-type]


def test_the_runner_refuses_videos_that_are_not_a_video_plan() -> None:
    runner = SuiteRunner(SALT, workers=1, progress=False)
    suite = Suite(id="nominal", task="reach", split="train", episodes=1)
    with pytest.raises(SuiteRunnerError, match="videos must be a VideoPlan, got str"):
        runner.run(
            suite,
            CallableAdapter("benchtop_grade.adapters:hold_position"),
            videos="outputs/videos",  # type: ignore[arg-type]
        )
