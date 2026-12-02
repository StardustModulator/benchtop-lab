# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Run every episode of a suite and resume from a checkpoint.

One worker runs in this process. More than one worker uses a process pool started with `spawn` (never
`fork`, which is unsafe with OpenGL and with threads). Every worker builds its own environment and calls
the same `run_episode`, so the records do not depend on how many workers ran them. Records are stored in
the plan's seed order, not the order they finished.

A checkpoint is a JSON line for the plan and then one JSON line per finished episode
(`benchtop_grade.checkpoint`). A `SuiteResult` is returned only when every seed has a record, because the
summary checks its counts against the episodes. Stopping early leaves the file consistent: a later call
with the same plan skips the seeds that are already in it.

GPU policies and batched vector environments are S26. This runner is the CPU path.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from multiprocessing.util import Finalize
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from benchtop_grade.checkpoint import Checkpoint, RunPlan
from benchtop_grade.episode import (
    assemble_suite,
    build_env,
    check_salt,
    resolved_config,
    run_episode,
    suite_seeds,
)
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import TASK_NAMES, Suite, SuiteResult
from benchtop_grade.progress import RunProgress, make_console
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.tasks import make_task

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_grade.adapters import PolicyAdapter
    from benchtop_grade.models import EpisodeRecord, PerturbationSpec, TaskName

__all__ = ["SuiteRun", "SuiteRunner", "default_worker_count"]

_MISSING_PREVIEW = 8
"""How many missing replay seeds an error message lists before saying "and N more"."""


def default_worker_count() -> int:
    """How many workers a suite uses when the caller does not choose.

    One less than the processor count `os.cpu_count()` reports, and at least one. The parent keeps a
    processor free. A machine that reports a single processor still gets one worker, which runs in the
    parent process. Python does not report physical cores portably, so this is the logical count.

    Returns:
        A positive integer.
    """
    return max(1, (os.cpu_count() or 2) - 1)


@dataclass(frozen=True, slots=True)
class SuiteRun:
    """The outcome of one call to `SuiteRunner.run`.

    Attributes:
        result: The suite summary when every seed has a record, otherwise `None`.
        episodes: Records in plan order, including ones loaded from the checkpoint.
        remaining: Seeds that still have no record, in plan order.
        checkpoint: The resume file, or `None` when the run kept nothing on disk.
    """

    result: SuiteResult | None
    episodes: tuple[EpisodeRecord, ...]
    remaining: tuple[int, ...]
    checkpoint: Path | None

    @property
    def complete(self) -> bool:
        """Whether every seed in the plan has a record."""
        return self.result is not None


@dataclass(frozen=True, slots=True)
class _WorkerSpec:
    """What one worker needs to build its environment and run episodes. Sent to spawned processes."""

    task: str
    config: EnvConfig
    perturbation: PerturbationSpec | None
    adapter: PolicyAdapter
    stages: tuple[str, ...]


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


class _Slot:
    """The worker state for this process. A pool worker has its own copy of the module."""

    state: _Worker | None = None
    finalizer: Finalize | None = None


_SLOT = _Slot()


def _worker_init(spec: _WorkerSpec) -> None:
    """Build this process's environment and bind the policy. Close the environment if binding fails."""
    if _SLOT.state is not None:
        _worker_close()
    env = build_env(spec.task, spec.config, spec.perturbation)
    try:
        spec.adapter.bind(env)
    except BaseException:
        env.close()
        raise
    state = _Worker(env=env, adapter=spec.adapter, stages=spec.stages)
    _SLOT.state = state
    # A spawned worker closes its environment through this Finalize when the pool shuts it down (the
    # worker leaves through sys.exit, which runs multiprocessing's finalizers). In-process runs cancel
    # it in _worker_close, so the environment is not kept alive past the run.
    _SLOT.finalizer = Finalize(state, _worker_close, exitpriority=10)


def _worker_episode(seed: int) -> EpisodeRecord:
    """Run one seed on this process's environment."""
    state = _SLOT.state
    if state is None:
        raise SuiteRunnerError(
            "A worker was asked to run an episode before it had an environment.",
            cause="The process started without the suite runner's initializer.",
            fix="This is a bug in the suite runner; report it.",
        )
    return run_episode(state.env, state.adapter, seed, state.stages)


def _worker_episode_safe(seed: int) -> EpisodeRecord | _WorkerFailure:
    """Run one seed and turn an unexpected exception into a value the parent can unpickle."""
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
        state.env.close()


class SuiteRunner:
    """Run a `Suite` with a policy adapter.

    Args:
        exam_salt: Project salt. Exam seeds are derived from it; train and val seeds are not, and the
            checkpoint records it either way. A non-empty string of at most 200 characters.
        env_config: Environment options. The suite's region replaces `env_config.region`. An expert adapter
            turns `environment_state` on. `episode_length=None` uses the task's default. `None` uses
            `EnvConfig()`.
        workers: Processes to use. `None` is `default_worker_count()`. `1` runs in this process, which is
            what a `CallableAdapter.from_callable` policy needs. The pool is never larger than the number of
            episodes still to run. `spawn`, never `fork`.
        console: Where progress is written. `None` builds one that honours `NO_COLOR` and `FORCE_COLOR`.
        progress: Print a bar on a terminal, or one line per episode when output is a pipe. `False` stays
            quiet.

    Raises:
        SuiteRunnerError: If `exam_salt`, `env_config` or `workers` cannot be used.

    Examples:
        >>> default_worker_count() >= 1
        True
        >>> SuiteRunner("p3-2026", workers=1).workers
        1
    """

    def __init__(
        self,
        exam_salt: str,
        env_config: EnvConfig | None = None,
        workers: int | None = None,
        console: Console | None = None,
        progress: bool = True,
    ) -> None:
        check_salt(exam_salt)
        if env_config is None:
            env_config = EnvConfig()
        elif not isinstance(env_config, EnvConfig):
            raise SuiteRunnerError(
                f"env_config must be an EnvConfig, got {type(env_config).__name__}.",
                cause="The runner builds a BenchtopEnv from that config.",
                fix="Pass EnvConfig(cameras=(), environment_state=True), or omit it for the defaults.",
            )
        if workers is not None:
            _require_workers(workers)
        self.exam_salt = exam_salt
        self.env_config = env_config
        self.workers = workers
        self.progress = progress
        self._console = console

    def run(
        self,
        suite: Suite,
        adapter: PolicyAdapter,
        *,
        task: str | None = None,
        checkpoint: Path | str | None = None,
        max_episodes: int | None = None,
    ) -> SuiteRun:
        """Run `suite` with `adapter`, resuming from `checkpoint` when it already holds episodes.

        Args:
            suite: The task, split, region, perturbation and episode count. `suite.task` may be omitted
                when `task` is passed (a rubric suite inherits the rubric's task, which the runner does
                not have).
            adapter: The policy. It is bound inside each worker, after that worker has built its environment.
            task: Task to run. Required when `suite.task` is unset. When both are set they have to match.
            checkpoint: JSONL file of finished episodes. `None` keeps them in memory for this call only.
            max_episodes: Run at most this many of the seeds that are not finished yet, then return with
                `result=None`. `None` runs until the plan is complete. `0` writes the plan and runs nothing.

        Returns:
            A `SuiteRun`. `result` is set only when every seed in the plan has a record. `episodes` is in
            plan order.

        Raises:
            SuiteRunnerError: If the suite, the policy or the checkpoint cannot be run. Episodes already
                written stay in the checkpoint.
            KeyboardInterrupt: If the run is interrupted. The checkpoint is left consistent.
        """
        if max_episodes is not None:
            _require_budget(max_episodes)
        plan, config = self._plan(suite, adapter, task)
        missing = adapter.missing_seeds(plan.seeds)
        if missing:
            raise _missing_seeds(missing)
        path = None if checkpoint is None else Path(checkpoint)
        store = Checkpoint(plan, path)
        stored = store.ordered()
        pending = store.pending()
        view = self._view(plan, completed=len(stored), successes=_successes(stored))
        if not pending:
            result = assemble_suite(plan, stored)
            view.summary(result)
            return _done(result, path)
        budget = _budget(pending, max_episodes)
        if not budget:
            view.stopped(path, len(pending))
            return _partial(stored, pending, path)
        worker_count = _worker_count(self.workers, len(budget))
        adapter.ensure_workers(worker_count)
        view.workers = worker_count
        spec = _WorkerSpec(
            task=plan.task,
            config=config,
            perturbation=plan.perturbation,
            adapter=adapter,
            stages=tuple(plan.stages),
        )
        try:
            with view:
                if worker_count == 1:
                    _run_here(spec, budget, store, view)
                else:
                    _run_pool(spec, budget, worker_count, store, view)
        except KeyboardInterrupt:
            view.stopped(path, len(store.pending()))
            raise
        except SuiteRunnerError:
            view.stopped(path, len(store.pending()))
            raise
        remaining = store.pending()
        finished = store.ordered()
        if remaining:
            view.stopped(path, len(remaining))
            return _partial(finished, remaining, path)
        result = assemble_suite(plan, finished)
        view.summary(result)
        return _done(result, path)

    def _plan(self, suite: Suite, adapter: PolicyAdapter, task: str | None) -> tuple[RunPlan, EnvConfig]:
        chosen = _resolve_task(suite, task)
        kind, ref = adapter.describe(chosen)
        config = resolved_config(
            self.env_config,
            region=suite.region,
            task=chosen,
            environment_state=adapter.needs_environment_state,
        )
        length = config.episode_length
        if length is None:
            raise SuiteRunnerError(
                f"The {chosen} environment has no episode length.",
                cause="The runner fills the length from the task when the config leaves it unset.",
                fix="This is a bug in the suite runner; report it.",
            )
        try:
            stages = list(make_task(chosen).stages)
        except ValueError as exc:
            raise SuiteRunnerError(
                str(exc),
                cause="The suite names a task this version of Benchtop Lab does not have.",
                fix=f"Use one of: {', '.join(TASK_NAMES)}.",
            ) from exc
        seeds = suite_seeds(suite.split, chosen, suite.episodes, self.exam_salt)
        try:
            plan = RunPlan(
                suite_id=suite.id,
                task=chosen,
                split=suite.split,
                region=suite.region,
                perturbation=suite.perturbation,
                exam_salt=self.exam_salt,
                seeds=seeds,
                stages=stages,
                policy_kind=kind,
                policy_ref=ref,
                fps=config.fps,
                episode_length=length,
                cameras=list(config.cameras),
                image_height=config.image_size[0],
                image_width=config.image_size[1],
                environment_state=config.environment_state,
                joint_noise=config.joint_noise,
                camera_jitter_m=config.camera_jitter_m,
            )
        except ValidationError as exc:
            raise SuiteRunnerError(
                f"Could not record the plan for suite {suite.id}.",
                cause=str(exc),
                fix="Check the exam salt, the suite id and the environment options.",
            ) from exc
        return plan, config

    def _view(self, plan: RunPlan, *, completed: int, successes: int) -> RunProgress:
        console = self._console if self._console is not None else make_console()
        return RunProgress(
            console,
            enabled=self.progress,
            total=len(plan.seeds),
            completed=completed,
            successes=successes,
            suite_id=plan.suite_id,
            task=plan.task,
            workers=1,
        )


def _resolve_task(suite: Suite, task: str | None) -> TaskName:
    """The task a call will run. The suite and the argument have to agree when both are set."""
    if task is None:
        if suite.task is None:
            raise SuiteRunnerError(
                f"Suite {suite.id!r} does not name a task.",
                cause="A suite inherits the rubric's task, and the runner does not have the rubric.",
                fix="Set the suite's task, or pass task='reach' to run().",
            )
        return suite.task
    if suite.task is not None and suite.task != task:
        raise SuiteRunnerError(
            f"Suite {suite.id!r} runs task {suite.task!r}, and the call asked for {task!r}.",
            cause="The task argument and the suite disagree.",
            fix=f"Pass task={suite.task!r}, or leave task unset.",
        )
    if task not in TASK_NAMES:
        raise SuiteRunnerError(
            f"Unknown task {task!r}.",
            cause="The suite runner only runs the tasks this version of Benchtop Lab ships.",
            fix=f"Use one of: {', '.join(TASK_NAMES)}.",
        )
    return task


def _require_workers(workers: int) -> None:
    count: object = workers
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise SuiteRunnerError(
            f"workers must be a positive integer, got {count!r}.",
            cause="Each worker is one process running episodes.",
            fix="Pass workers=1 to run in this process, or omit workers for one per processor, less one.",
        )


def _worker_count(requested: int | None, pending: int) -> int:
    """`requested`, or the default, and never more than the episodes still to run."""
    count = default_worker_count() if requested is None else requested
    return min(count, pending)


def _require_budget(max_episodes: int) -> None:
    count: object = max_episodes
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise SuiteRunnerError(
            f"max_episodes must be a non-negative integer, got {count!r}.",
            cause="It is how many unfinished seeds to run on this call.",
            fix="Omit max_episodes to run the rest of the suite, or pass 0 to write the plan and stop.",
        )


def _budget(pending: Sequence[int], max_episodes: int | None) -> list[int]:
    if max_episodes is None:
        return list(pending)
    return list(pending[:max_episodes])


def _missing_seeds(missing: Sequence[int]) -> SuiteRunnerError:
    shown = ", ".join(str(seed) for seed in list(missing)[:_MISSING_PREVIEW])
    extra_count = len(missing) - _MISSING_PREVIEW
    extra = f" and {extra_count} more" if extra_count > 0 else ""
    return SuiteRunnerError(
        f"The policy has no recording for {len(missing)} seeds: {shown}{extra}.",
        cause="A replay can only run the seeds it was given.",
        fix="Add those recordings, or run a suite whose seeds are all in the replay.",
    )


def _successes(episodes: Sequence[EpisodeRecord]) -> int:
    return sum(episode.success for episode in episodes)


def _done(result: SuiteResult, path: Path | None) -> SuiteRun:
    return SuiteRun(result, tuple(result.episodes), (), path)


def _partial(episodes: Sequence[EpisodeRecord], remaining: Sequence[int], path: Path | None) -> SuiteRun:
    return SuiteRun(None, tuple(episodes), tuple(remaining), path)


def _seed_failure(seed: int, exc: Exception) -> SuiteRunnerError:
    return SuiteRunnerError(
        f"Seed {seed} stopped the suite: {type(exc).__name__}: {exc}",
        cause="The episode raised something other than a policy failure.",
        fix="The traceback above is the error. Finished seeds stay in the checkpoint.",
    )


def _run_here(spec: _WorkerSpec, seeds: Sequence[int], store: Checkpoint, view: RunProgress) -> None:
    """Run seeds in this process. The environment is closed before this returns."""
    _worker_init(spec)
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


def _run_pool(
    spec: _WorkerSpec, seeds: Sequence[int], workers: int, store: Checkpoint, view: RunProgress
) -> None:
    """Run seeds in a spawn pool. Results are appended as they finish; the caller sorts them."""
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_worker_init,
        initargs=(spec,),
    )
    failed = False
    try:
        futures = {pool.submit(_worker_episode_safe, seed): seed for seed in seeds}
        for future in as_completed(futures):
            record = _take(future, futures[future])
            store.append(record)
            view.episode(record)
    except BaseException:
        failed = True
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
    """Stop the pool. A shutdown error must not hide the exception that aborted the run."""
    try:
        pool.shutdown(wait=not failed, cancel_futures=failed)
    except Exception:
        if not failed:
            raise
