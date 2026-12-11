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

A checkpoint on a GPU (`LeRobotCheckpointAdapter(device=...)`) runs with one worker, in this process
(ADR-034); stepping a batch of environments per GPU call is a follow-up.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from benchtop_grade._pool import WorkerSpec, run_in_pool, run_in_process
from benchtop_grade.checkpoint import Checkpoint, RunPlan
from benchtop_grade.episode import (
    assemble_suite,
    check_salt,
    resolved_config,
    suite_seeds,
)
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import TASK_NAMES, Suite, SuiteResult
from benchtop_grade.progress import RunProgress, make_console
from benchtop_grade.video import VideoPlan
from benchtop_sim.env import EnvConfig
from benchtop_sim.tasks import make_task

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_grade.adapters import PolicyAdapter
    from benchtop_grade.models import EpisodeRecord, TaskName

__all__ = ["SuiteRun", "SuiteRunner", "default_worker_count"]

_MISSING_PREVIEW = 8
"""How many missing replay seeds an error message lists before saying "and N more"."""


def default_worker_count() -> int:
    """How many workers a suite uses when the caller does not choose.

    One less than the processors this process may use, and at least one. The parent keeps a processor
    free. A machine (or container) with a single usable processor still gets one worker, which runs in the
    parent process. The count is `os.process_cpu_count()` on Python 3.13+, else the CPU affinity mask
    (`os.sched_getaffinity`, which honours `taskset` and cpusets), else `os.cpu_count()`. Python does not
    report physical cores portably, so these are logical processors.

    Returns:
        A positive integer.
    """
    return max(1, _usable_cpus() - 1)


def _usable_cpus() -> int:
    process_count = getattr(os, "process_cpu_count", None)
    if callable(process_count):
        found = process_count()
        if isinstance(found, int) and found > 0:
            return found
    affinity = getattr(os, "sched_getaffinity", None)
    if callable(affinity):
        try:
            return max(1, len(affinity(0)))
        except OSError:
            pass
    return os.cpu_count() or 2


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
        videos: VideoPlan | None = None,
        seeds: Sequence[int] | None = None,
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
            videos: Film the episodes and keep failures and sampled successes under
                `videos.run_dir / videos.folder / suite.id` (`benchtop_grade.video`). Needs offscreen
                rendering (`MUJOCO_GL=egl`). Keep the checkpoint in the same run folder: records store video
                paths relative to it. `None` films nothing.
            seeds: Run only these seeds of the plan (for example a sample `benchtop grade --verify` re-runs),
                then return; `result` is set only if that leaves no seed of the plan unfinished. Every seed
                must belong to the plan. `None` runs every pending seed.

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
        if videos is not None and not isinstance(videos, VideoPlan):
            raise SuiteRunnerError(
                f"videos must be a VideoPlan, got {type(videos).__name__}.",
                cause="The runner reads the run folder and the video options from it.",
                fix="Pass videos=VideoPlan(run_dir), or omit it to film nothing.",
            )
        plan, config = self._plan(suite, adapter, task)
        chosen = _chosen_seeds(plan.seeds, seeds)
        missing = adapter.missing_seeds(plan.seeds if chosen is None else chosen)
        if missing:
            raise _missing_seeds(missing)
        path = None if checkpoint is None else Path(checkpoint)
        store = Checkpoint(plan, path)
        stored = store.ordered()
        pending = store.pending()
        if chosen is not None:
            wanted = set(chosen)
            pending = [seed for seed in pending if seed in wanted]
        view = self._view(plan, completed=len(stored), successes=_successes(stored))
        if not pending and not store.pending():
            result = assemble_suite(plan, stored)
            view.summary(result)
            return _done(result, path)
        budget = _budget(pending, max_episodes)
        if not budget:
            view.stopped(path, len(store.pending()))
            return _partial(stored, store.pending(), path)
        worker_count = _worker_count(self.workers, len(budget), adapter)
        adapter.ensure_workers(worker_count)
        view.workers = worker_count
        spec = WorkerSpec(
            task=plan.task,
            config=config,
            perturbation=plan.perturbation,
            instructions=plan.instructions,
            adapter=adapter,
            stages=tuple(plan.stages),
            suite_id=plan.suite_id,
            videos=videos,
        )
        try:
            with view:
                if worker_count == 1:
                    run_in_process(spec, budget, store, view)
                else:
                    run_in_pool(spec, budget, worker_count, store, view)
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
                instructions=suite.instructions,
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


def _worker_count(requested: int | None, pending: int, adapter: PolicyAdapter) -> int:
    """`requested`, or the default capped by the adapter, and never more than the episodes still to run."""
    if requested is None:
        limit = adapter.default_workers_limit
        count = default_worker_count() if limit is None else min(default_worker_count(), limit)
    else:
        count = requested
    return min(count, pending)


def _require_budget(max_episodes: int) -> None:
    count: object = max_episodes
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise SuiteRunnerError(
            f"max_episodes must be a non-negative integer, got {count!r}.",
            cause="It is how many unfinished seeds to run on this call.",
            fix="Omit max_episodes to run the rest of the suite, or pass 0 to write the plan and stop.",
        )


def _chosen_seeds(plan_seeds: Sequence[int], seeds: Sequence[int] | None) -> list[int] | None:
    """Check a seed subset against the plan; `None` means every seed."""
    if seeds is None:
        return None
    chosen = list(seeds)
    allowed = set(plan_seeds)
    if foreign := [seed for seed in chosen if seed not in allowed]:
        shown = ", ".join(str(seed) for seed in foreign[:_MISSING_PREVIEW])
        raise SuiteRunnerError(
            f"{len(foreign)} of the requested seeds are not in this suite's plan: {shown}.",
            cause="Only the suite's own seeds can be run, because the records are checked against its plan.",
            fix="Pick seeds from the suite (results.json lists them per episode), or pass seeds=None.",
        )
    if len(set(chosen)) != len(chosen):
        raise SuiteRunnerError(
            "The requested seeds list a seed more than once.",
            cause="Each seed is one episode, run once.",
            fix="Remove the repeated seeds.",
        )
    return chosen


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
