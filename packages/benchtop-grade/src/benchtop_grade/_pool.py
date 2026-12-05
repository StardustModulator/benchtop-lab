# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Where a suite's episodes run: this process, or a `spawn` process pool (ADR-032).

Each process holds one environment and one bound adapter in `_SLOT`. The pool keeps at most two jobs per
worker submitted, so an error or Ctrl-C cancels the rest at once and waits for at most one running episode
per worker. A worker whose setup fails reports why with the first seed it is given, instead of dying.

`_SLOT` is module state, so one process runs one suite at a time; do not call `SuiteRunner.run` from two
threads at once.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.util import Finalize
from typing import TYPE_CHECKING

from benchtop_grade.episode import build_env, run_episode
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.video import EpisodeCapture

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_grade.checkpoint import Checkpoint
    from benchtop_grade.models import EpisodeRecord, PerturbationSpec
    from benchtop_grade.policy_adapter import PolicyAdapter
    from benchtop_grade.progress import RunProgress
    from benchtop_grade.video import VideoPlan
    from benchtop_sim.env import BenchtopEnv, EnvConfig

__all__ = ["WorkerSpec", "run_in_pool", "run_in_process"]

_LOG = logging.getLogger(__name__)

_JOBS_PER_WORKER = 2
"""Jobs kept submitted per worker: one running and one queued, so no worker waits for the parent."""


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    """What one worker needs to build its environment and run episodes. Sent to spawned processes."""

    task: str
    config: EnvConfig
    perturbation: PerturbationSpec | None
    adapter: PolicyAdapter
    stages: tuple[str, ...]
    suite_id: str = ""
    videos: VideoPlan | None = None
    instructions: str | None = None


@dataclass(frozen=True, slots=True)
class _WorkerFailure:
    """A failure that survived the trip back from a worker. Rebuilt into a `SuiteRunnerError`."""

    what: str
    cause: str
    fix: str


@dataclass
class _Worker:
    """The environment and adapter bound inside one process."""

    env: BenchtopEnv
    adapter: PolicyAdapter
    stages: tuple[str, ...]
    perturbation: str | None = None
    capture: EpisodeCapture | None = None


class _Slot:
    """The worker state for this process. A pool worker has its own copy of the module."""

    state: _Worker | None = None
    finalizer: Finalize | None = None
    failure: _WorkerFailure | None = None


_SLOT = _Slot()


def _worker_init(spec: WorkerSpec) -> None:
    """Build this process's environment and bind the policy. Close the environment if binding fails."""
    if _SLOT.state is not None:
        _worker_close()
    env = build_env(spec.task, spec.config, spec.perturbation, instructions=spec.instructions)
    try:
        spec.adapter.bind(env)
    except BaseException:
        env.close()
        raise
    capture = None if spec.videos is None else EpisodeCapture(spec.videos, spec.suite_id)
    family = None if spec.perturbation is None else spec.perturbation.family
    state = _Worker(env=env, adapter=spec.adapter, stages=spec.stages, perturbation=family, capture=capture)
    _SLOT.state = state
    # A spawned worker closes its environment through this Finalize when the pool shuts it down (the
    # worker leaves through sys.exit, which runs multiprocessing's finalizers). In-process runs cancel
    # it in _worker_close, so the environment is not kept alive past the run.
    _SLOT.finalizer = Finalize(state, _worker_close, exitpriority=10)


def _pool_init(spec: WorkerSpec) -> None:
    """A pool worker's initializer. A setup error is kept and reported with the first seed it is given.

    Raising here would kill the worker and leave the parent only "a process died", with the reason in a
    raw traceback on stderr.
    """
    _SLOT.failure = None
    try:
        _worker_init(spec)
    except Exception as exc:  # noqa: BLE001  (returned to the parent by _worker_episode_safe)
        _SLOT.failure = _setup_failure(exc)


def _setup_failure(exc: Exception) -> _WorkerFailure:
    if isinstance(exc, SuiteRunnerError):
        return _WorkerFailure(exc.what, exc.cause, exc.fix)
    return _WorkerFailure(
        f"Could not set up the environment or the policy: {type(exc).__name__}: {exc}",
        "Building the environment or binding the policy raised before any episode ran.",
        "Rerun with workers=1 to see the full traceback. Finished seeds stay in the checkpoint.",
    )


def _worker_episode(seed: int) -> EpisodeRecord:
    """Run one seed on this process's environment."""
    state = _SLOT.state
    if state is None:
        raise SuiteRunnerError(
            "A worker was asked to run an episode before it had an environment.",
            cause="The process started without the suite runner's initializer.",
            fix="This is a bug in the suite runner; report it.",
        )
    return run_episode(
        state.env, state.adapter, seed, state.stages, capture=state.capture, perturbation=state.perturbation
    )


def _worker_episode_safe(seed: int) -> EpisodeRecord | _WorkerFailure:
    """Run one seed and turn an unexpected exception into a value the parent can unpickle."""
    if _SLOT.failure is not None:
        return _SLOT.failure
    try:
        return _worker_episode(seed)
    except SuiteRunnerError as exc:
        return _WorkerFailure(exc.what, exc.cause, exc.fix)
    except Exception as exc:  # noqa: BLE001  (the parent reports it and stops the suite)
        return _WorkerFailure(
            f"Seed {seed} stopped the suite: {type(exc).__name__}: {exc}",
            "The episode raised something other than a policy failure.",
            "Rerun with workers=1 to see the traceback. Finished seeds stay in the checkpoint.",
        )


def _worker_close() -> None:
    """Close this process's policy and environment. Safe to call more than once."""
    finalizer = _SLOT.finalizer
    _SLOT.finalizer = None
    if finalizer is not None and finalizer.still_active():
        finalizer.cancel()
    state = _SLOT.state
    _SLOT.state = None
    if state is None:
        return
    try:
        state.adapter.close()
    finally:
        try:
            if state.capture is not None:
                state.capture.close()
        finally:
            state.env.close()


def _seed_failure(seed: int, exc: Exception) -> SuiteRunnerError:
    return SuiteRunnerError(
        f"Seed {seed} stopped the suite: {type(exc).__name__}: {exc}",
        cause="The episode raised something other than a policy failure.",
        fix="The traceback above is the error. Finished seeds stay in the checkpoint.",
    )


def run_in_process(spec: WorkerSpec, seeds: Sequence[int], store: Checkpoint, view: RunProgress) -> None:
    """Run seeds in this process, in order. The environment is closed before this returns."""
    try:
        _worker_init(spec)
    except SuiteRunnerError:
        raise
    except Exception as exc:
        failure = _setup_failure(exc)
        raise SuiteRunnerError(failure.what, cause=failure.cause, fix=failure.fix) from exc
    try:
        for seed in seeds:
            try:
                record = _worker_episode(seed)
            except SuiteRunnerError:
                raise
            except Exception as exc:
                raise _seed_failure(seed, exc) from exc
            store.append(record)
            view.episode(record)
    finally:
        # An episode error is the one to report, and a finished run's records are already stored, so a
        # failing close() is logged rather than raised. A spawned worker's close runs in its Finalize,
        # where multiprocessing also only reports it.
        _close_quietly()


def _close_quietly() -> None:
    """Close the in-process worker. Close errors are logged, never raised."""
    try:
        _worker_close()
    except Exception:  # noqa: BLE001  (logged; the episode error in flight is re-raised)
        _LOG.warning("Closing the policy or the environment also failed.", exc_info=True)


def run_in_pool(
    spec: WorkerSpec, seeds: Sequence[int], workers: int, store: Checkpoint, view: RunProgress
) -> None:
    """Run seeds in a spawn pool. Records are appended as they finish; the caller sorts them.

    At most `_JOBS_PER_WORKER * workers` jobs are submitted at a time. When a seed fails or the run is
    interrupted, every job not yet started is cancelled and the pool waits only for the episodes already
    running, so no work continues after this returns.
    """
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_pool_init,
        initargs=(spec,),
    )
    queue = iter(seeds)
    pending: dict[Future[EpisodeRecord | _WorkerFailure], int] = {}
    failed = False
    try:
        for seed in itertools.islice(queue, _JOBS_PER_WORKER * workers):
            pending[pool.submit(_worker_episode_safe, seed)] = seed
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=pending.__getitem__):
                record = _take(future, pending.pop(future))
                store.append(record)
                view.episode(record)
                for seed in itertools.islice(queue, 1):
                    pending[pool.submit(_worker_episode_safe, seed)] = seed
    except BaseException:
        failed = True
        for future in pending:
            future.cancel()
        raise
    finally:
        _shutdown(pool, failed=failed)


def _take(future: Future[EpisodeRecord | _WorkerFailure], seed: int) -> EpisodeRecord:
    try:
        outcome = future.result()
    except BrokenProcessPool as exc:
        raise SuiteRunnerError(
            f"A worker process died while running seed {seed}.",
            cause="The worker crashed, often while building the environment or the policy.",
            fix=(
                "Rerun with workers=1 to see the error in this process. "
                "Finished seeds stay in the checkpoint."
            ),
        ) from exc
    if isinstance(outcome, _WorkerFailure):
        raise SuiteRunnerError(outcome.what, cause=outcome.cause, fix=outcome.fix)
    return outcome


def _shutdown(pool: ProcessPoolExecutor, *, failed: bool) -> None:
    """Stop the pool and wait for its workers. A shutdown error must not hide the exception in flight."""
    try:
        pool.shutdown(wait=True, cancel_futures=failed)
    except Exception:
        if not failed:
            raise
        _LOG.warning("Shutting down the worker pool also failed.", exc_info=True)
