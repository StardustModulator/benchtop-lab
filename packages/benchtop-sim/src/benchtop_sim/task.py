# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The contract between a task and `BenchtopEnv`.

A task says what the scene contains, how an episode starts, what the instruction is and when the episode
has succeeded. The environment owns everything else: physics stepping, units, cameras, random streams,
episode length and the Gymnasium API. Concrete tasks (`reach`, `push`, ...) subclass `Task`.

The order of calls in one episode is:

1. `sample_init(rng, region)` with the episode's `objects` stream and the configured workspace region;
   then the environment applies the returned `InitState` (adding initial joint noise from its own
   `joints` stream) and runs `mujoco.mj_forward`.
2. `begin_episode(model, data)` once the initial state is in place, to clear per-episode bookkeeping
   such as hold counters.
3. `instruction(rng)` with the `language` stream; the result becomes `env.task_description`. It may
   read what `sample_init` or `begin_episode` chose (e.g. which cube to name).
4. After every control step: `evaluate(model, data)`, then `metrics(model, data)`. Per-episode metrics
   (PLAN §6.5, e.g. path length) are accumulated by the task across these calls.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

from benchtop_sim.so101 import HOME, NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping

    import mujoco
    import numpy as np

    from benchtop_sim.regions import Region
    from benchtop_sim.scene import SceneSpec

__all__ = ["InitState", "ObjectPose", "Task", "TaskStatus", "validate_task"]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class ObjectPose:
    """Where a movable object starts.

    Attributes:
        pos: Position of the object's centre in the world frame, metres.
        quat: Orientation as a unit quaternion `(w, x, y, z)`.
    """

    pos: Vec3
    quat: Quat = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos", tuple(float(v) for v in self.pos))
        object.__setattr__(self, "quat", tuple(float(v) for v in self.quat))
        pos: tuple[float, ...] = self.pos
        quat: tuple[float, ...] = self.quat
        if len(pos) != 3 or not all(math.isfinite(v) for v in self.pos):  # noqa: PLR2004
            raise ValueError(f"ObjectPose: `pos` must be three finite numbers (metres), got {self.pos!r}.")
        if len(quat) != 4 or not all(math.isfinite(v) for v in self.quat):  # noqa: PLR2004
            raise ValueError(
                f"ObjectPose: `quat` must be four finite numbers (w, x, y, z), got {self.quat!r}."
            )
        if abs(math.sqrt(sum(q * q for q in self.quat)) - 1.0) > 1e-6:  # noqa: PLR2004
            raise ValueError(f"ObjectPose: `quat` must be a unit quaternion (w, x, y, z), got {self.quat!r}.")


def _home() -> tuple[float, ...]:
    return HOME


@dataclass(frozen=True, slots=True)
class InitState:
    """The initial state a task asks for, before the environment's joint noise.

    Attributes:
        joints: Arm joint targets in LeRobot units (degrees; gripper 0 to 100), in `JOINTS` order.
            Defaults to `HOME`.
        objects: Start poses of movable and mocap objects by name. Objects left out start where their
            `ObjectSpec` puts them.

    Examples:
        >>> InitState(objects={"cube": ObjectPose((0.25, 0.0, 0.015))}).joints == HOME
        True
    """

    joints: tuple[float, ...] = field(default_factory=_home)
    objects: Mapping[str, ObjectPose] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints", tuple(float(v) for v in self.joints))
        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))
        if len(self.joints) != NUM_JOINTS or not all(math.isfinite(v) for v in self.joints):
            raise ValueError(
                f"InitState: `joints` must be {NUM_JOINTS} finite numbers in LeRobot units "
                f"(degrees, gripper 0-100), got {self.joints!r}."
            )
        for name, pose in self.objects.items():
            if not isinstance(pose, ObjectPose):
                raise ValueError(
                    f"InitState: the pose of {name!r} must be an `ObjectPose`, got {type(pose).__name__}."
                )

    def __hash__(self) -> int:
        return hash((self.joints, tuple(sorted(self.objects.items()))))


@dataclass(frozen=True, slots=True)
class TaskStatus:
    """What a task reports about the state after one control step.

    Attributes:
        success: Whether the full success condition holds now (including any hold or resting window).
        stage: The furthest of the task's `stages` the current state shows, or `None` if none yet. The
            environment remembers the furthest stage of the whole episode.
        failure_flags: Names of failure modes seen in this step, e.g. `"dropped"` (see PLAN §7.4).
    """

    success: bool
    stage: str | None = None
    failure_flags: frozenset[str] = frozenset()


class Task(ABC):
    """Base class of every Benchtop task.

    Subclasses set the three class attributes and implement `scene_spec`, `instruction` and `evaluate`.
    A task instance belongs to one environment; it may keep per-episode state, cleared in `begin_episode`.

    Attributes:
        name: Short identifier, e.g. `"reach"`. Also `env.task`, the name LeRobot reports.
        stages: Ordered stage names, e.g. `("reach", "hold")`; the last one is reached on success.
        episode_length: Default step limit at 30 fps; the episode is truncated when it runs out.
        metric_help: One plain sentence per metric that `metrics` reports, with its unit; shown by
            `benchtop envs show`. Every reported metric must have one (the task contract tests check it).
        task_version: Bumped whenever the task's physics, randomization or success logic changes, so grades
            recorded against an older version are flagged as stale (ARCHITECTURE §5.4). Starts at 1.
    """

    name: ClassVar[str]
    stages: ClassVar[tuple[str, ...]]
    episode_length: ClassVar[int]
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType({})
    task_version: ClassVar[int] = 1

    @abstractmethod
    def scene_spec(self) -> SceneSpec:
        """Return the scene: the arm, the table and the task's objects, cameras and lights."""

    @abstractmethod
    def instruction(self, rng: np.random.Generator) -> str:
        """Return the natural-language instruction of the episode, e.g. `"Touch the red sphere."`.

        Args:
            rng: The episode's `language` stream, for tasks with several wordings.
        """

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """Sample the initial state of an episode.

        The default starts at `HOME` with every object where its `ObjectSpec` puts it, whatever the region.

        Args:
            rng: The episode's `objects` stream. Use only this generator.
            region: The workspace region to place targets and objects in (`benchtop_sim.regions`):
                `"in_distribution"` or `"extrapolation"`.
        """
        del rng, region
        return InitState()

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:  # noqa: B027
        """Clear per-episode state; called after the initial state is applied and before the first step.

        The default does nothing.
        """

    @abstractmethod
    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check the success condition and the stage after one control step.

        Called exactly once per step, so it may count consecutive steps for hold windows.
        """

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """Return task-specific metrics after a step (merged into `info["metrics"]`).

        The default reports none. Names must not clash with the environment's own metrics.
        """
        del model, data
        return {}


def validate_task(task: object) -> None:
    """Check a task's class attributes before an environment is built around it.

    Raises:
        TypeError: If `task` is not a `Task`.
        ValueError: If `name`, `stages`, `episode_length` or `task_version` is missing or malformed.
    """
    if not isinstance(task, Task):
        raise TypeError(f"BenchtopEnv needs a benchtop_sim Task, got {type(task).__name__}.")
    name = getattr(task, "name", None)
    stages = getattr(task, "stages", None)
    length = getattr(task, "episode_length", None)
    owner = type(task).__name__
    if not (isinstance(name, str) and name):
        raise ValueError(f"{owner}: set the class attribute `name` to a non-empty string.")
    if not (isinstance(stages, tuple) and stages and all(isinstance(s, str) and s for s in stages)):
        raise ValueError(f"{owner}: set `stages` to a non-empty tuple of stage names.")
    if len(set(stages)) != len(stages):
        raise ValueError(f"{owner}: `stages` lists a stage twice: {stages!r}.")
    if not (isinstance(length, int) and not isinstance(length, bool) and length > 0):
        raise ValueError(f"{owner}: set `episode_length` to a positive number of steps, got {length!r}.")
    version = getattr(task, "task_version", None)
    if not (isinstance(version, int) and not isinstance(version, bool) and version >= 1):
        raise ValueError(f"{owner}: set `task_version` to a positive integer, got {version!r}.")
