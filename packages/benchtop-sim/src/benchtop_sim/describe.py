# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a task is, as plain data: its spaces, stages, metrics, regions and scene (`benchtop envs show`).

`describe_task` builds the task's environment (without rendering anything) and reads the facts from it, so the
description cannot drift from what an environment really does: the observation and action spaces are the
environment's own, and the metric names are those a real episode reports. The prose comes from the task: its
module docstring (the summary) and `Task.metric_help`.

Examples:
    >>> info = describe_task("reach")
    >>> info.stages
    ('reach', 'hold')
    >>> [entry.key for entry in info.observation]
    ['pixels.front', 'pixels.wrist', 'agent_pos', 'environment_state']
"""

from __future__ import annotations

import inspect
import re
import sys
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import numpy as np
from gymnasium import spaces

from benchtop_sim.env import ENV_METRICS, BenchtopEnv, EnvConfig
from benchtop_sim.regions import REGIONS, Workspace
from benchtop_sim.so101 import JOINT_LIMITS, LEROBOT_SIM
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.regions import Region, Sector
    from benchtop_sim.scene import ObjectSpec
    from benchtop_sim.task import Task

__all__ = [
    "ENV_METRIC_HELP",
    "ActionEntry",
    "MetricEntry",
    "ObjectEntry",
    "ObservationEntry",
    "RegionEntry",
    "TaskInfo",
    "describe_task",
    "task_doc",
    "task_summary",
]

ENV_METRIC_HELP: Final[Mapping[str, str]] = MappingProxyType(
    {
        "success": "1 on the step the task succeeds, else 0.",
        "stage_reached": "How many of the task's stages have been reached (0 to the number of stages).",
        "time_to_success": "Seconds to success, or the time limit if it ran out (check success first).",
    }
)
"""One sentence for each metric the environment adds to every task's (`ENV_METRICS`)."""

_REPO_REFERENCE: Final = re.compile(
    r" \((?:see )?(?:PLAN|ARCHITECTURE|ADR)[^)]*\)|\s*\(see the module docstring\)"
)
_REGION_HELP: Final[Mapping[Region, str]] = MappingProxyType(
    {
        "in_distribution": "Where demonstrations and the training and validation seeds start.",
        "extrapolation": "A ring around it (the outer sector minus the inner one), for generalisation exams.",
    }
)
_OBSERVATION_ORDER: Final = ("pixels", "agent_pos", "environment_state")
_OBSERVATION_HELP: Final[Mapping[str, str]] = MappingProxyType(
    {
        "agent_pos": "Measured joint positions, in the action's units",
        "environment_state": "Privileged object poses: position (m) and quaternion per object",
    }
)


@dataclass(frozen=True, slots=True)
class ObservationEntry:
    """One observation array.

    Attributes:
        key: Name in the observation dict; images are `pixels.<camera>`. LeRobot calls them
            `observation.images.<camera>`, `observation.state` and `observation.environment_state`.
        shape: Array shape.
        dtype: NumPy dtype name.
        description: What the array holds.
        optional: Whether it is present only when an `EnvConfig` option asks for it.
    """

    key: str
    shape: tuple[int, ...]
    dtype: str
    description: str
    optional: bool = False

    @property
    def lerobot_key(self) -> str:
        """The feature name LeRobot uses, e.g. `observation.images.front` or `observation.state`."""
        if self.key.startswith("pixels."):
            return "observation.images." + self.key.removeprefix("pixels.")
        return "observation.state" if self.key == "agent_pos" else f"observation.{self.key}"


@dataclass(frozen=True, slots=True)
class ActionEntry:
    """One action (and state) dimension.

    Attributes:
        name: LeRobot feature name, e.g. `shoulder_pan.pos`.
        low: Lowest target.
        high: Highest target.
        unit: `"degrees"` or `"percent open"` (gripper: 0 closed, 100 open).
    """

    name: str
    low: float
    high: float
    unit: str


@dataclass(frozen=True, slots=True)
class MetricEntry:
    """One metric in `info["metrics"]`.

    Attributes:
        name: Metric name.
        description: One sentence with its unit; empty if the task documents none.
        source: `"task"` for the task's own metrics, `"env"` for those every environment adds.
    """

    name: str
    description: str
    source: str


@dataclass(frozen=True, slots=True)
class RegionEntry:
    """A workspace region a task can start episodes in.

    Attributes:
        name: `"in_distribution"` or `"extrapolation"`.
        radius_m: `(min, max)` horizontal distance from the arm's base, metres (outer bounds for the ring).
        yaw_deg: `(min, max)` direction, degrees counter-clockwise from straight ahead (`+x`).
        height_m: `(min, max)` height above the table, metres.
        description: What the region is for.
    """

    name: Region
    radius_m: tuple[float, float]
    yaw_deg: tuple[float, float]
    height_m: tuple[float, float]
    description: str


@dataclass(frozen=True, slots=True)
class ObjectEntry:
    """One object in the task's scene.

    Attributes:
        name: Object (body) name.
        shape: `"box"`, `"sphere"`, `"cylinder"` or `"bin"`.
        size_m: MuJoCo sizes: half-lengths (box), radius (sphere), radius and half-height (cylinder),
            outside half-lengths and wall thickness (bin).
        role: `"movable"`, `"target marker"` (placed by the task, never collides), `"placed fixture"`
            (placed by the task, collides, physics never moves it) or `"fixed"`.
    """

    name: str
    shape: str
    size_m: tuple[float, ...]
    role: str


@dataclass(frozen=True, slots=True)
class TaskInfo:
    """Everything `benchtop envs show` prints about a task.

    Attributes:
        name: Task name.
        summary: One sentence.
        details: The task's full description (Markdown), without the summary.
        instruction: An example instruction (episodes may vary the wording).
        stages: Ordered stage names; the last is reached on success.
        episode_length: Default step limit.
        fps: Control rate.
        cameras: Cameras the scene has (all can be observed).
        objects: Objects in the scene besides the arm and table.
        observation: The default observation, plus the optional arrays.
        action: The six joint targets, in order.
        metrics: The task's metrics, then the environment's.
        regions: Workspace regions, or empty when the task places nothing by region.
    """

    name: str
    summary: str
    details: str
    instruction: str
    stages: tuple[str, ...]
    episode_length: int
    fps: int
    cameras: tuple[str, ...]
    objects: tuple[ObjectEntry, ...]
    observation: tuple[ObservationEntry, ...]
    action: tuple[ActionEntry, ...]
    metrics: tuple[MetricEntry, ...]
    regions: tuple[RegionEntry, ...]

    @property
    def episode_seconds(self) -> float:
        """The default episode limit in seconds."""
        return self.episode_length / self.fps


def task_doc(task: Task) -> str:
    """The task's description: its module docstring (the fullest one), else the class docstring.

    Cross-references into the repository's planning docs are removed; they mean nothing to a reader of a task
    card or the CLI.
    """
    module = sys.modules.get(type(task).__module__)
    doc = inspect.getdoc(module) if module is not None else None
    text = (doc or inspect.getdoc(type(task)) or f"The `{task.name}` task.").strip()
    return _REPO_REFERENCE.sub("", text)


def task_summary(task: Task) -> tuple[str, str]:
    """Split `task_doc` into a one-sentence summary and the remaining details.

    Returns:
        `(summary, details)`. The summary drops the leading "`name`: " and starts with a capital letter.
    """
    lead, _, details = task_doc(task).partition("\n\n")
    lead = " ".join(lead.split()).removeprefix(f"`{task.name}`: ")
    return lead[:1].upper() + lead[1:], details.strip()


def describe_task(name: str) -> TaskInfo:
    """Describe a registered task from its environment.

    Builds two environments (no rendering): one with the default configuration and `environment_state` for the
    spaces, and a state-only one that runs `reset(seed=0)` to list the metrics an episode reports.

    Args:
        name: A task in `benchtop_sim.TASKS`.

    Returns:
        The task's description.

    Raises:
        ValueError: If no task has that name.
    """
    task = make_task(name)
    summary, details = task_summary(task)
    scene = task.scene_spec()
    has_state = any(obj.placeable for obj in scene.objects)
    env = BenchtopEnv(task, EnvConfig(environment_state=has_state))
    try:
        observation = _observation_entries(env.observation_space, env.config.cameras)
        instruction = env.task_description
    finally:
        env.close()
    return TaskInfo(
        name=task.name,
        summary=summary,
        details=details,
        instruction=instruction,
        stages=task.stages,
        episode_length=task.episode_length,
        fps=int(str(LEROBOT_SIM["fps"])),
        cameras=scene.camera_names,
        objects=tuple(
            ObjectEntry(
                obj.name,
                obj.shape,
                tuple(float(v) for v in obj.size),
                _role(obj),
            )
            for obj in scene.objects
        ),
        observation=observation,
        action=tuple(
            ActionEntry(
                f"{limit.name}.pos",
                limit.lerobot_min,
                limit.lerobot_max,
                "degrees" if limit.unit == "deg" else "percent open",
            )
            for limit in JOINT_LIMITS
        ),
        metrics=_metric_entries(name),
        regions=_region_entries(getattr(task, "workspace", None)),
    )


def _role(obj: ObjectSpec) -> str:
    if obj.movable:
        return "movable"
    if obj.mocap:
        return "placed fixture" if obj.collide else "target marker"
    return "fixed"


def _observation_entries(
    space: spaces.Dict, default_cameras: tuple[str, ...]
) -> tuple[ObservationEntry, ...]:
    entries: list[ObservationEntry] = []
    for key, sub in space.spaces.items():
        if isinstance(sub, spaces.Dict):
            entries.extend(
                ObservationEntry(
                    f"{key}.{camera}",
                    _shape(box),
                    _dtype(box),
                    f"{camera} camera, RGB",
                    optional=camera not in default_cameras,
                )
                for camera, box in sub.spaces.items()
            )
        else:
            entries.append(
                ObservationEntry(
                    key,
                    _shape(sub),
                    _dtype(sub),
                    _OBSERVATION_HELP.get(key, ""),
                    optional=key == "environment_state",
                )
            )
    return tuple(sorted(entries, key=lambda entry: _OBSERVATION_ORDER.index(entry.key.split(".")[0])))


def _shape(space: spaces.Space[object]) -> tuple[int, ...]:
    return tuple(int(v) for v in (space.shape or ()))


def _dtype(space: spaces.Space[object]) -> str:
    return np.dtype(space.dtype).name


def _metric_entries(name: str) -> tuple[MetricEntry, ...]:
    """The metrics a real episode reports: the task's (read after a seeded reset), then the environment's."""
    task = make_task(name)
    env = BenchtopEnv(task, EnvConfig(cameras=()))
    try:
        env.reset(seed=0)
        reported = list(task.metrics(env.model, env.data))
    finally:
        env.close()
    own = tuple(MetricEntry(metric, task.metric_help.get(metric, ""), "task") for metric in reported)
    return own + tuple(MetricEntry(metric, ENV_METRIC_HELP[metric], "env") for metric in ENV_METRICS)


def _region_entries(workspace: object) -> tuple[RegionEntry, ...]:
    if not isinstance(workspace, Workspace):
        return ()
    sectors: dict[Region, Sector] = {
        "in_distribution": workspace.in_distribution,
        "extrapolation": workspace.outer,
    }
    return tuple(
        RegionEntry(
            region,
            sectors[region].radius,
            sectors[region].yaw_deg,
            sectors[region].height,
            _REGION_HELP[region],
        )
        for region in REGIONS
    )
