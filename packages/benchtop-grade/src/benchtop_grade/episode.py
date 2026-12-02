# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Run one episode and turn it into an [EpisodeRecord][benchtop_grade.models.EpisodeRecord].

The record stores the PLAN §6.5 metrics the results schema knows about. Task metrics that are not in that
schema (for example `min_distance_m`) are left out, not rejected, so a new diagnostic does not break the
runner. Failure categories and videos are filled in by S27; this module leaves them empty. The stage funnel
is counted here so a finished suite validates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
from pydantic import ValidationError

from benchtop_core.stats import wilson_interval
from benchtop_grade.adapters import PolicyAdapter, as_action
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.models import TASK_NAMES, EpisodeMetrics, EpisodeRecord, Region, StageCount, SuiteResult
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.perturbations import PerturbationSpec as SimPerturbationSpec
from benchtop_sim.route import route_name
from benchtop_sim.splits import SeedSplits
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from benchtop_grade.checkpoint import RunPlan
    from benchtop_grade.models import PerturbationSpec, Split

__all__ = [
    "assemble_suite",
    "build_env",
    "resolved_config",
    "run_episode",
    "stage_funnel",
    "suite_seeds",
]

_FLOAT_METRICS: tuple[str, ...] = (
    "path_length_m",
    "joint_jerk",
    "max_contact_force",
    "final_object_error_m",
)
_COUNT_METRICS: tuple[str, ...] = ("collisions_with_obstacle", "drops")
_COUNT_TOLERANCE: float = 1e-6
"""How far a reported count may sit from a whole number and still be that count."""


def suite_seeds(split: Split, task: str, n: int, exam_salt: str) -> list[int]:
    """The first `n` seeds of a split.

    Train seeds are `0 .. n-1` and val seeds start at `1_000_000_000` (see `benchtop_sim.splits`). Exam
    seeds are derived from `exam_salt` and the task, so the same salt always grades the same episodes.
    `exam_salt` is ignored for train and val but still checked, because the checkpoint records it.

    Args:
        split: `train`, `val` or `exam`.
        task: Task name. Exam seeds depend on it; train and val seeds do not.
        n: How many seeds. A suite asks for between 1 and 10,000.
        exam_salt: Project salt. Required for `exam`.

    Returns:
        `n` seeds in the order the report will list them.

    Raises:
        SuiteRunnerError: If the split is not that long, or the salt is not usable.

    Examples:
        >>> suite_seeds("train", "reach", 3, "p3-2026")
        [0, 1, 2]
    """
    check_salt(exam_salt)
    count: object = n
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise SuiteRunnerError(
            f"A suite needs at least one episode, got {count!r}.",
            cause="The episode count has to be a positive integer.",
            fix="Set the suite's episodes to a number from 1 to 10000.",
        )
    if split not in ("train", "val", "exam"):
        raise SuiteRunnerError(
            f"Unknown split {split!r}.",
            cause="A suite's split is train, val or exam.",
            fix="Set the suite's split to one of those three.",
        )
    splits = SeedSplits()
    try:
        if split == "exam":
            return splits.exam(task, exam_salt, count)
        block = splits.train(task) if split == "train" else splits.val(task)
    except ValueError as exc:
        raise SuiteRunnerError(
            f"Could not draw {split} seeds for task {task!r}: {exc}.",
            cause="The task name or the exam salt is empty, or the count is out of range.",
            fix="Use a task name such as 'reach' and a non-empty exam salt such as 'p3-2026'.",
        ) from exc
    if count > len(block):
        raise SuiteRunnerError(
            f"The {split} split has {len(block)} seeds and the suite asks for {count}.",
            cause=f"SeedSplits ships {len(block)} {split} seeds.",
            fix=f"Lower the suite's episodes to {len(block)} or fewer.",
        )
    return list(block[:count])


def resolved_config(base: EnvConfig, *, region: str, task: str, environment_state: bool) -> EnvConfig:
    """The environment options a suite actually runs with.

    The suite's region replaces `base.region`. `episode_length` is filled from the task when `base` leaves
    it as `None`, so the checkpoint records the limit that was used. `environment_state` is turned on when
    the adapter needs object poses (an expert) and left as `base` set it otherwise.

    Args:
        base: Options from the runner. `EnvConfig()` when the caller passed none.
        region: The suite's workspace region.
        task: Task name, used for the default episode length.
        environment_state: Force object poses into the observation.

    Returns:
        A config with an explicit episode length and region.

    Raises:
        SuiteRunnerError: If `task` is unknown or `base` is not an `EnvConfig`.
    """
    if not isinstance(base, EnvConfig):
        raise SuiteRunnerError(
            f"env_config must be an EnvConfig, got {type(base).__name__}.",
            cause="The runner builds a BenchtopEnv from that config.",
            fix="Pass EnvConfig(cameras=(), environment_state=True), or omit it for the defaults.",
        )
    if region not in ("in_distribution", "extrapolation"):
        raise SuiteRunnerError(
            f"Unknown region {region!r}.",
            cause="A suite's region is in_distribution or extrapolation.",
            fix="Set the suite's region to one of those two.",
        )
    try:
        length = base.episode_length
        if length is None:
            length = int(make_task(task).episode_length)
    except ValueError as exc:
        raise SuiteRunnerError(
            str(exc),
            cause="The suite names a task this version of Benchtop Lab does not have.",
            fix=f"Use one of: {', '.join(TASK_NAMES)}.",
        ) from exc
    state = True if environment_state else base.environment_state
    # `region` is checked above. replace() still sees a plain str.
    return replace(base, region=cast("Region", region), environment_state=state, episode_length=length)


def build_env(task: str, config: EnvConfig, perturbation: PerturbationSpec | None) -> BenchtopEnv:
    """Build one environment for a worker.

    A perturbation spec is converted to the simulator's own spec and built here, so each worker owns a
    fresh perturbation (they keep per-episode state).

    Args:
        task: Task name.
        config: Resolved options from `resolved_config`.
        perturbation: The suite's perturbation, or `None`.

    Returns:
        An environment reset has not been called on. The caller closes it.

    Raises:
        SuiteRunnerError: If the task, cameras or perturbation cannot be built.
    """
    sim_perturbation = None
    if perturbation is not None:
        try:
            sim_perturbation = SimPerturbationSpec(perturbation.family, perturbation.severity).build()
        except ValueError as exc:
            raise SuiteRunnerError(
                f"Could not build perturbation {perturbation.label()}: {exc}.",
                cause="The family or the severity is not one the simulator ships.",
                fix="Use a family from the rubric schema (lighting, object_mass, ...) at severity 1, 2 or 3.",
            ) from exc
    try:
        return BenchtopEnv(make_task(task), config, perturbation=sim_perturbation)
    except (TypeError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Could not build the {task!r} environment: {exc}.",
            cause="The task name, a camera name or the configuration is not valid.",
            fix="Check EnvConfig.cameras against the task's scene (front and wrist) and the task name.",
        ) from exc


def run_episode(env: BenchtopEnv, adapter: PolicyAdapter, seed: int, stages: Sequence[str]) -> EpisodeRecord:
    """Run one episode and return its record.

    A policy that fails to act (`PolicyActError`) ends the episode as a failure at the stage reached so
    far. The other seeds still run. Anything else — a broken environment, a bug — propagates.

    Args:
        env: An open environment. `reset(seed=seed)` is called here.
        adapter: A bound policy.
        seed: The episode seed. It is written into `info["seed"]` before `reset` and `act`.
        stages: The task's stages, in order, used to check that a success reached the last one.

    Returns:
        The episode record. `failure_category` and `video` are left empty for S27.

    Raises:
        SuiteRunnerError: If the environment rejects the seed or the record does not validate.
    """
    try:
        obs, info = env.reset(seed=seed)
    except ValueError as exc:
        raise SuiteRunnerError(
            f"Could not reset seed {seed}: {exc}.",
            cause="The seed is out of range or the environment is closed.",
            fix="Use a seed in [0, 2**63 - 1] and build a new environment if this one was closed.",
        ) from exc
    step_info = _with_seed(info, seed)
    try:
        adapter.reset(obs, step_info)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            # `as_action` already refused a wrong shape or a non-finite target (a policy failure). An
            # error from `step` itself is an environment or task bug and stops the suite (ADR-032).
            action = as_action(adapter.act(obs, step_info))
            obs, _reward, terminated, truncated, info = env.step(action)
            step_info = _with_seed(info, seed)
    except PolicyActError:
        return _record(env, step_info, seed=seed, success=False, stages=stages)
    return _record(env, step_info, seed=seed, success=bool(terminated), stages=stages)


def stage_funnel(stages: Sequence[str], episodes: Sequence[EpisodeRecord]) -> list[StageCount]:
    """How many episodes entered each stage.

    An episode enters a stage when its furthest stage is that one or a later one. Episodes that reached
    no stage add nothing. The list is always one row per stage, including zeros, so a report can draw the
    whole funnel.

    Args:
        stages: Stage names in task order.
        episodes: The suite's episodes.

    Returns:
        One `StageCount` per stage.

    Raises:
        SuiteRunnerError: If a record names a stage the task does not have, or a stage is listed twice.

    Examples:
        >>> from benchtop_grade.models import EpisodeRecord
        >>> episodes = [EpisodeRecord(seed=0, success=False, stage_reached="reach", steps=10)]
        >>> [row.entered for row in stage_funnel(("reach", "hold"), episodes)]
        [1, 0]
    """
    index = {stage: position for position, stage in enumerate(stages)}
    if len(index) != len(tuple(stages)):
        raise SuiteRunnerError(
            f"Stage list {tuple(stages)} names a stage twice.",
            cause="The funnel counts each stage once, in task order.",
            fix="This is a bug in the task definition; report it.",
        )
    furthest: list[int] = []
    for episode in episodes:
        stage = episode.stage_reached
        if stage is None:
            continue
        try:
            furthest.append(index[stage])
        except KeyError:
            raise SuiteRunnerError(
                f"Episode {episode.seed} reached stage {stage!r}, which is not in {tuple(stages)}.",
                cause="The record names a stage this task does not have.",
                fix="This is a bug in the runner or the task; keep the checkpoint and report it.",
            ) from None
    return [
        StageCount(stage=stage, entered=sum(position <= reached for reached in furthest))
        for position, stage in enumerate(stages)
    ]


def assemble_suite(plan: RunPlan, episodes: Sequence[EpisodeRecord]) -> SuiteResult:
    """Build the suite result for a finished plan.

    Episodes are ordered by the plan's seed list, whatever order they finished in. The Wilson interval is
    `benchtop_core.stats.wilson_interval` of the success count. `taxonomy_counts` is empty until S27.

    Args:
        plan: The run that produced the episodes.
        episodes: One record per seed in the plan.

    Returns:
        A `SuiteResult` that validates against the episodes.

    Raises:
        SuiteRunnerError: If a seed is missing or repeated, or the result does not validate.
    """
    by_seed: dict[int, EpisodeRecord] = {}
    for episode in episodes:
        if episode.seed in by_seed:
            raise SuiteRunnerError(
                f"Seed {episode.seed} was recorded twice.",
                cause="The suite assembled two records for one seed.",
                fix="This is a bug in the suite runner; keep the checkpoint and report it.",
            )
        by_seed[episode.seed] = episode
    missing = [seed for seed in plan.seeds if seed not in by_seed]
    extra = sorted(set(by_seed) - set(plan.seeds))
    if missing or extra:
        raise SuiteRunnerError(
            f"Cannot summarise suite {plan.suite_id}: missing seeds {missing[:5]}, unexpected {extra[:5]}.",
            cause="The records do not cover the plan's seed list exactly.",
            fix="Resume the checkpoint instead of assembling a partial run.",
        )
    ordered = [by_seed[seed] for seed in plan.seeds]
    successes = sum(episode.success for episode in ordered)
    n = len(ordered)
    interval = wilson_interval(successes, n)
    try:
        return SuiteResult(
            suite_id=plan.suite_id,
            task=plan.task,
            split=plan.split,
            region=plan.region,
            perturbation=plan.perturbation,
            n=n,
            successes=successes,
            rate=successes / n,
            lb95=interval.low,
            ub95=interval.high,
            stage_funnel=stage_funnel(plan.stages, ordered),
            episodes=ordered,
        )
    except (ValidationError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Could not build the result for suite {plan.suite_id}: {exc}.",
            cause="The episode records disagree with the summary the results schema requires.",
            fix="This is a bug in the suite runner; keep the checkpoint and report it.",
        ) from exc


def _record(
    env: BenchtopEnv, info: Mapping[str, object], *, seed: int, success: bool, stages: Sequence[str]
) -> EpisodeRecord:
    stage = env.stage or None
    if success and stage is None:
        raise SuiteRunnerError(
            f"Episode {seed} succeeded but reached no stage.",
            cause="The environment reported success before the task entered its first stage.",
            fix="This is a bug in the task; report it with the seed.",
        )
    if success and stages and stage != stages[-1]:
        raise SuiteRunnerError(
            f"Episode {seed} succeeded at stage {stage!r}, not the last stage {stages[-1]!r}.",
            cause=(
                "A success has to reach the task's last stage "
                "(the environment does this on the success step)."
            ),
            fix="This is a bug in the task or the runner; report it with the seed.",
        )
    raw = info.get("metrics", {})
    if not isinstance(raw, Mapping):
        raise SuiteRunnerError(
            f"Episode {seed} info['metrics'] is a {type(raw).__name__}, not a mapping.",
            cause="The environment always reports metrics as a dict.",
            fix="This is a bug in the environment; report it with the seed.",
        )
    instruction = env.task_description
    text = instruction.strip() or None
    if text is not None and len(text) > 500:  # noqa: PLR2004  (EpisodeRecord.instruction max_length)
        raise SuiteRunnerError(
            f"Episode {seed} instruction is {len(text)} characters; the maximum stored is 500.",
            cause="The results schema limits the instruction length.",
            fix="Shorten the task's instruction.",
        )
    try:
        return EpisodeRecord(
            seed=seed,
            success=success,
            stage_reached=stage,
            steps=env.elapsed_steps,
            metrics=_metrics(raw, success=success, steps=env.elapsed_steps, fps=env.fps),
            instruction=text,
        )
    except (ValidationError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Episode {seed} produced a record the results schema rejected: {exc}.",
            cause="A metric was negative or infinite, or the outcome contradicts itself.",
            fix="This is a bug in the task metrics or the runner; report it with the seed.",
        ) from exc


def _metrics(raw: Mapping[str, object], *, success: bool, steps: int, fps: float) -> EpisodeMetrics:
    fields: dict[str, object] = {}
    for name in _FLOAT_METRICS:
        if name in raw:
            fields[name] = _nonnegative(raw[name], name)
    for name in _COUNT_METRICS:
        if name in raw:
            fields[name] = _count(raw[name], name)
    if "wrong_object" in raw:
        fields["wrong_object"] = _flag(raw["wrong_object"])
    if "route" in raw:
        fields["route"] = _route(raw["route"])
    if success:
        fields["time_to_success"] = steps / fps
    return EpisodeMetrics.model_validate(fields)


def _nonnegative(value: object, name: str) -> float:
    number = _finite(value, name)
    if number < 0:
        raise SuiteRunnerError(
            f"Metric {name} is {number}, which is negative.",
            cause="The results schema stores this metric as a number >= 0.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    return number


def _count(value: object, name: str) -> int:
    number = _finite(value, name)
    nearest = round(number)
    if number < 0 or abs(number - nearest) > _COUNT_TOLERANCE:
        raise SuiteRunnerError(
            f"Metric {name} is {number}, not a whole number >= 0.",
            cause="Drops and collision counts are integers.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    return nearest


def _flag(value: object) -> bool:
    number = _finite(value, "wrong_object")
    if number == 0.0:
        return False
    if number == 1.0:
        return True
    raise SuiteRunnerError(
        f"Metric wrong_object is {number}, not 0 or 1.",
        cause="The task reports 1 once any other cube has been in the box, else 0.",
        fix="This is a bug in the task's metrics(); report it.",
    )


def _route(value: object) -> str:
    number = _finite(value, "route")
    try:
        return route_name(number)
    except ValueError as exc:
        raise SuiteRunnerError(
            f"Metric route is {number}, not a route code.",
            cause="obstacle_place reports +1 left, −1 right and 0 none.",
            fix="This is a bug in the task's metrics(); report it.",
        ) from exc


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise SuiteRunnerError(
            f"Metric {name} is {value!r}, not a number.",
            cause="Environment metrics are floats.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    number = float(value)
    if not math.isfinite(number):
        raise SuiteRunnerError(
            f"Metric {name} is {value!r}, which is not finite.",
            cause="A metric was NaN or infinite, and results.json cannot store that.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    return number


def _with_seed(info: Mapping[str, object], seed: int) -> dict[str, object]:
    """A copy of `info` that carries the episode seed. The environment's dict is not modified."""
    return {**info, "seed": seed}


def check_salt(exam_salt: object) -> None:
    """Refuse an exam salt `results.json` cannot store: it must be a trimmed, non-empty string of ≤ 200 chars.

    Raises:
        SuiteRunnerError: If the salt is not such a string.
    """
    if not isinstance(exam_salt, str) or not exam_salt.strip() or exam_salt != exam_salt.strip():
        raise SuiteRunnerError(
            f"exam_salt must be a non-empty string, got {exam_salt!r}.",
            cause="Exam seeds are a function of this salt, and the results file records it.",
            fix="Pass the project's exam salt, for example exam_salt='p3-2026'.",
        )
    if len(exam_salt) > 200:  # noqa: PLR2004  (Results.exam_salt max_length)
        raise SuiteRunnerError(
            f"exam_salt is {len(exam_salt)} characters; the maximum is 200.",
            cause="The results schema limits the salt length.",
            fix="Use a shorter salt.",
        )
