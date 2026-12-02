# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What the failure classifier sees of an episode: a compact per-step trace (PLAN §7.4).

The environment reports, after every step, the furthest stage reached (`info["stage"]`) and the task's
running metrics (`info["metrics"]`), and the observation carries the measured joint positions
(`agent_pos`). A [TraceRecorder][benchtop_grade.trace.TraceRecorder] keeps only what
[classify][benchtop_grade.taxonomy.classify] needs from them: the stage index per step, the joints, the
cumulative drop and obstacle-contact counts, and the final metrics. Images are never kept.

Everything here is plain data, so a test can build an [EpisodeTrace][benchtop_grade.trace.EpisodeTrace]
by hand ("a synthetic trace") and check the classifier without running MuJoCo.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeGuard

import numpy as np

from benchtop_grade.errors import SuiteRunnerError

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["EpisodeTrace", "TraceRecorder"]

_JOINTS = 6
"""`agent_pos` holds five arm joints in degrees and the gripper (0 closed, 100 open)."""

NO_STAGE = -1
"""Stage index of a step at which the episode had not entered the task's first stage."""


@dataclass(frozen=True, slots=True, eq=False)
class EpisodeTrace:
    """One finished episode, step by step, as the classifier reads it.

    Attributes:
        task: Task name, e.g. `pick_place`.
        stages: The task's stages in order.
        fps: Control steps per second.
        stage_index: `(T,)` index into `stages` of the furthest stage after each step; `-1` before the
            first stage. Never decreases (stages are never un-reached).
        joints: `(T + 1, 6)` measured joint positions, at reset and after each step (`agent_pos`).
        drops: `(T,)` cumulative count of grasped objects let go in the air (the `drops` metric; zeros for
            tasks that do not report it).
        obstacle_contacts: `(T,)` cumulative control steps with the arm or the object touching the obstacle
            (the `collisions_with_obstacle` metric; zeros when the task has no obstacle).
        metrics: The task's metrics after the last step.
        success: Whether the episode ended in success.
        truncated: Whether it ran out of time (the episode-length limit).
        policy_failed: Whether the policy raised or returned an unusable action, which ended the episode.
        perturbation: The suite's perturbation family, e.g. `action_noise`, or `None`.
    """

    task: str
    stages: tuple[str, ...]
    fps: float
    stage_index: npt.NDArray[np.int16]
    joints: npt.NDArray[np.float32]
    drops: npt.NDArray[np.int32]
    obstacle_contacts: npt.NDArray[np.int32]
    metrics: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    success: bool = False
    truncated: bool = False
    policy_failed: bool = False
    perturbation: str | None = None

    def __post_init__(self) -> None:
        steps = len(self.stage_index)
        problems = []
        if not (math.isfinite(self.fps) and self.fps > 0):
            problems.append(f"fps must be positive, got {self.fps}")
        if self.joints.shape != (steps + 1, _JOINTS):
            problems.append(f"joints has shape {self.joints.shape}, expected {(steps + 1, _JOINTS)}")
        for name in ("drops", "obstacle_contacts"):
            shape = getattr(self, name).shape
            if shape != (steps,):
                problems.append(f"{name} has shape {shape}, expected {(steps,)}")
        if steps and (self.stage_index.min() < NO_STAGE or self.stage_index.max() >= len(self.stages)):
            problems.append(f"stage_index must lie in [-1, {len(self.stages) - 1}]")
        if steps > 1 and np.any(np.diff(self.stage_index) < 0):
            problems.append("stage_index decreases; the furthest stage is never un-reached")
        if self.success and self.truncated:
            problems.append("an episode cannot both succeed and run out of time")
        if problems:
            raise ValueError(f"EpisodeTrace ({self.task}): " + "; ".join(problems) + ".")

    @property
    def steps(self) -> int:
        """Number of control steps taken."""
        return len(self.stage_index)

    @property
    def furthest(self) -> int:
        """Index of the furthest stage reached, or `-1` if none."""
        return int(self.stage_index[-1]) if self.steps else NO_STAGE

    def reached(self, stage: str | None) -> bool:
        """Whether the episode entered `stage` (always `False` for `None` or a stage the task lacks)."""
        if stage is None or stage not in self.stages:
            return False
        return self.furthest >= self.stages.index(stage)

    def first_step_at(self, stage: str) -> int | None:
        """The first step (1-based) at which `stage` had been reached, or `None` if it never was."""
        if stage not in self.stages:
            return None
        hits = np.flatnonzero(self.stage_index >= self.stages.index(stage))
        return int(hits[0]) + 1 if hits.size else None

    def seconds(self, step: int) -> float:
        """Time at the end of control step `step` (1-based), in seconds."""
        return step / self.fps


class TraceRecorder:
    """Collect an [EpisodeTrace][benchtop_grade.trace.EpisodeTrace] while an episode runs.

    Call `reset` with what `env.reset` returned, `step` with what every `env.step` returned, then `finish`.

    Args:
        task: Task name.
        stages: The task's stages in order.
        fps: Control steps per second.
        perturbation: The suite's perturbation family, or `None`.

    Examples:
        >>> import numpy as np
        >>> recorder = TraceRecorder("reach", ("reach", "hold"), fps=30.0)
        >>> recorder.reset({"agent_pos": np.zeros(6, np.float32)}, {"stage": "", "metrics": {}})
        >>> recorder.step({"agent_pos": np.ones(6, np.float32)}, {"stage": "reach", "metrics": {}})
        >>> trace = recorder.finish(success=False, truncated=True)
        >>> (trace.steps, trace.furthest, trace.joints.shape)
        (1, 0, (2, 6))
    """

    def __init__(
        self, task: str, stages: tuple[str, ...], fps: float, perturbation: str | None = None
    ) -> None:
        self.task = task
        self.stages = tuple(stages)
        self.fps = float(fps)
        self.perturbation = perturbation
        self._index = {stage: position for position, stage in enumerate(self.stages)}
        self._stage: list[int] = []
        self._joints: list[npt.NDArray[np.float32]] = []
        self._drops: list[int] = []
        self._contacts: list[int] = []
        self._metrics: Mapping[str, object] = {}

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Start a new episode from the reset observation."""
        self._stage.clear()
        self._joints.clear()
        self._drops.clear()
        self._contacts.clear()
        self._joints.append(_joints(obs))
        self._metrics = _metrics(info)

    def step(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Record the state after one control step."""
        if not self._joints:
            raise SuiteRunnerError(
                "TraceRecorder.step() was called before reset().",
                cause="A trace starts from the reset observation.",
                fix="This is a bug in the suite runner; report it.",
            )
        self._stage.append(self._stage_of(info))
        self._joints.append(_joints(obs))
        self._metrics = _metrics(info)
        self._drops.append(_count(self._metrics, "drops"))
        self._contacts.append(_count(self._metrics, "collisions_with_obstacle"))

    def finish(self, *, success: bool, truncated: bool, policy_failed: bool = False) -> EpisodeTrace:
        """The trace of the episode recorded so far.

        Args:
            success: Whether the episode succeeded.
            truncated: Whether it hit the episode-length limit.
            policy_failed: Whether the policy's failure ended it.

        Returns:
            The trace. The recorder can be reset and reused.
        """
        if not self._joints:
            raise SuiteRunnerError(
                "TraceRecorder.finish() was called before reset().",
                cause="A trace starts from the reset observation.",
                fix="This is a bug in the suite runner; report it.",
            )
        stage_index = np.maximum.accumulate(np.asarray(self._stage, dtype=np.int16)) if self._stage else None
        numbers = {name: float(value) for name, value in self._metrics.items() if _is_number(value)}
        return EpisodeTrace(
            task=self.task,
            stages=self.stages,
            fps=self.fps,
            stage_index=stage_index if stage_index is not None else np.zeros(0, dtype=np.int16),
            joints=np.stack(self._joints).astype(np.float32, copy=False),
            drops=np.asarray(self._drops, dtype=np.int32),
            obstacle_contacts=np.asarray(self._contacts, dtype=np.int32),
            metrics=MappingProxyType(numbers),
            success=success,
            truncated=truncated,
            policy_failed=policy_failed,
            perturbation=self.perturbation,
        )

    def _stage_of(self, info: Mapping[str, object]) -> int:
        stage = info.get("stage")
        if stage in (None, ""):
            return NO_STAGE
        if not isinstance(stage, str) or stage not in self._index:
            raise SuiteRunnerError(
                f"The environment reported stage {stage!r}, which is not one of {self.stages}.",
                cause="info['stage'] names the furthest of the task's stages, or '' before the first.",
                fix="This is a bug in the task; report it with the seed.",
            )
        return self._index[stage]


def _joints(obs: Mapping[str, object]) -> npt.NDArray[np.float32]:
    position = np.asarray(obs.get("agent_pos"), dtype=np.float32)
    if position.shape != (_JOINTS,):
        raise SuiteRunnerError(
            f"The observation's agent_pos has shape {position.shape}, not (6,).",
            cause="Every Benchtop observation carries the six measured joint positions.",
            fix="This is a bug in the environment; report it.",
        )
    return position


def _metrics(info: Mapping[str, object]) -> Mapping[str, object]:
    raw = info.get("metrics", {})
    return raw if isinstance(raw, Mapping) else {}


def _is_number(value: object) -> TypeGuard[int | float | np.number[Any]]:
    return isinstance(value, int | float | np.number) and not isinstance(value, bool)


def _count(metrics: Mapping[str, object], name: str) -> int:
    value = metrics.get(name, 0.0)
    if not _is_number(value):
        return 0
    number = float(value)
    return round(number) if math.isfinite(number) and number > 0 else 0
