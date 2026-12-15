# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Worker-slot internals of the suite pool, exercised in this process (no spawn, so each test is fast)."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING

import pytest

import benchtop_grade._pool as pool_module
from benchtop_grade._pool import WorkerSpec
from benchtop_grade.adapters import CallableAdapter
from benchtop_grade.episode import build_env
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeRecord
from benchtop_sim.env import EnvConfig

if TYPE_CHECKING:
    from collections.abc import Iterator

HOME = [0.0, -60.0, 60.0, 35.0, 0.0, 30.0]


@pytest.fixture(autouse=True)
def clean_slot() -> Iterator[None]:
    """Every test starts and ends with an empty worker slot."""
    pool_module._worker_close()
    pool_module._SLOT.failure = None
    yield
    pool_module._worker_close()
    pool_module._SLOT.failure = None


class _Tracked:
    """A policy that counts binds and closes; `bind` can be told to fail."""

    def __init__(self, fail_bind: BaseException | None = None) -> None:
        self.fail_bind = fail_bind
        self.binds = 0
        self.closes = 0

    def bind(self, env: object) -> None:
        self.binds += 1
        if self.fail_bind is not None:
            raise self.fail_bind

    def act(self, obs: object) -> object:
        return HOME

    def close(self) -> None:
        self.closes += 1


def _spec(policy: object, **overrides: object) -> WorkerSpec:
    values: dict[str, object] = {
        "task": "reach",
        "config": EnvConfig(cameras=(), episode_length=2),
        "perturbation": None,
        "adapter": CallableAdapter.from_callable(policy, ref="tracked"),
        "stages": ("reach", "hold"),
    }
    values.update(overrides)
    return WorkerSpec(**values)  # type: ignore[arg-type]


def test_init_replaces_and_closes_the_previous_worker() -> None:
    first, second = _Tracked(), _Tracked()
    pool_module._worker_init(_spec(first))
    old_env = pool_module._SLOT.state.env  # type: ignore[union-attr]
    pool_module._worker_init(_spec(second))
    assert first.closes == 1
    assert old_env is not pool_module._SLOT.state.env  # type: ignore[union-attr]
    assert second.binds == 1


def test_a_failing_bind_closes_the_environment_and_leaves_no_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []
    real_build = build_env

    def build(*args: object, **kwargs: object) -> object:
        env = real_build(*args, **kwargs)  # type: ignore[arg-type]
        real_close = env.close

        def close() -> None:
            closed.append(True)
            real_close()

        env.close = close  # type: ignore[method-assign]
        return env

    monkeypatch.setattr(pool_module, "build_env", build)
    with pytest.raises(SuiteRunnerError, match=r"bind\(env\) raised OSError: no camera"):
        pool_module._worker_init(_spec(_Tracked(OSError("no camera"))))
    assert closed == [True]
    assert pool_module._SLOT.state is None


def test_pool_init_keeps_the_setup_error_for_the_first_seed() -> None:
    pool_module._pool_init(_spec(_Tracked(OSError("no camera"))))
    outcome = pool_module._worker_episode_safe(0)
    assert isinstance(outcome, pool_module._WorkerFailure)
    assert "OSError: no camera" in outcome.what
    with pytest.raises(SuiteRunnerError, match="no camera"):
        pool_module._take(_done(outcome), 0)  # type: ignore[arg-type]


def test_pool_init_reports_an_unexpected_setup_error_plainly(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> object:
        raise RuntimeError("GL context lost")

    monkeypatch.setattr(pool_module, "build_env", broken)
    pool_module._pool_init(_spec(_Tracked()))
    failure = pool_module._SLOT.failure
    assert failure is not None
    assert failure.what == "Could not set up the environment or the policy: RuntimeError: GL context lost"
    assert "workers=1" in failure.fix


def test_a_successful_pool_init_clears_an_earlier_failure() -> None:
    pool_module._SLOT.failure = pool_module._WorkerFailure("old", "c", "f")
    pool_module._pool_init(_spec(_Tracked()))
    assert getattr(pool_module._SLOT, "failure") is None  # noqa: B009  (mypy narrowed it to the old value)
    outcome = pool_module._worker_episode_safe(0)
    assert isinstance(outcome, EpisodeRecord)
    assert outcome.steps == 2


def test_an_episode_without_an_environment_is_a_runner_bug() -> None:
    with pytest.raises(SuiteRunnerError, match="before it had an environment"):
        pool_module._worker_episode(0)
    outcome = pool_module._worker_episode_safe(0)
    assert isinstance(outcome, pool_module._WorkerFailure)
    assert "before it had an environment" in outcome.what


def test_an_unexpected_episode_error_is_returned_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    pool_module._worker_init(_spec(_Tracked()))

    def crash(*args: object, **kwargs: object) -> object:
        raise KeyError("stage")

    monkeypatch.setattr(pool_module, "run_episode", crash)
    outcome = pool_module._worker_episode_safe(3)
    assert isinstance(outcome, pool_module._WorkerFailure)
    assert outcome.what == "Seed 3 stopped the suite: KeyError: 'stage'"


def test_close_is_safe_twice_and_closes_the_policy_once() -> None:
    policy = _Tracked()
    pool_module._worker_init(_spec(policy))
    pool_module._worker_close()
    pool_module._worker_close()
    assert policy.closes == 1
    assert pool_module._SLOT.state is None
    assert pool_module._SLOT.finalizer is None


def test_close_still_closes_the_environment_when_the_policy_close_fails() -> None:
    class BadClose(_Tracked):
        def close(self) -> None:
            raise OSError("socket")

    pool_module._worker_init(_spec(BadClose()))
    env = pool_module._SLOT.state.env  # type: ignore[union-attr]
    with pytest.raises(OSError, match="socket"):
        pool_module._worker_close()
    assert pool_module._SLOT.state is None
    with pytest.raises(Exception):  # noqa: B017, PT011  (a closed environment refuses to reset)
        env.reset(seed=0)


def _done(value: object) -> Future[object]:
    future: Future[object] = Future()
    future.set_result(value)
    return future


def test_take_reports_a_dead_worker_with_the_seed() -> None:
    future: Future[object] = Future()
    future.set_exception(BrokenProcessPool("terminated abruptly"))
    with pytest.raises(SuiteRunnerError, match="A worker process died while running seed 7"):
        pool_module._take(future, 7)  # type: ignore[arg-type]


def test_take_returns_a_record() -> None:
    record = EpisodeRecord(seed=1, success=False, stage_reached=None, steps=2)
    assert pool_module._take(_done(record), 1) is record  # type: ignore[arg-type]


class _Pool:
    def __init__(self) -> None:
        self.calls: list[tuple[bool, bool]] = []

    def shutdown(self, *, wait: bool, cancel_futures: bool) -> None:
        self.calls.append((wait, cancel_futures))
        raise RuntimeError("pool already broken")


def test_a_shutdown_error_is_raised_after_success(caplog: pytest.LogCaptureFixture) -> None:
    pool = _Pool()
    with pytest.raises(RuntimeError, match="pool already broken"):
        pool_module._shutdown(pool, failed=False)  # type: ignore[arg-type]
    assert pool.calls == [(True, False)]


def test_a_shutdown_error_does_not_hide_the_failure_in_flight(caplog: pytest.LogCaptureFixture) -> None:
    pool = _Pool()
    with caplog.at_level(logging.WARNING, logger=pool_module.__name__):
        pool_module._shutdown(pool, failed=True)  # type: ignore[arg-type]
    assert pool.calls == [(True, True)]
    assert "Shutting down the worker pool also failed" in caplog.text
