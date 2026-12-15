# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The Benchtop task suite (PLAN §6.2). Each task is a `benchtop_sim.task.Task` subclass.

Examples:
    >>> make_task("reach").name
    'reach'
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from benchtop_sim.tasks.obstacle_place import ObstaclePlaceTask
from benchtop_sim.tasks.pick_lift import PickLiftTask
from benchtop_sim.tasks.pick_place import PickPlaceTask
from benchtop_sim.tasks.push import PushTask
from benchtop_sim.tasks.reach import ReachTask
from benchtop_sim.tasks.sort import SortTask
from benchtop_sim.tasks.stack import StackTask

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.task import Task

__all__ = [
    "TASKS",
    "ObstaclePlaceTask",
    "PickLiftTask",
    "PickPlaceTask",
    "PushTask",
    "ReachTask",
    "SortTask",
    "StackTask",
    "make_task",
]

TASKS: Final[Mapping[str, type[Task]]] = MappingProxyType(
    {
        task.name: task
        for task in (ReachTask, PushTask, PickLiftTask, PickPlaceTask, SortTask, StackTask, ObstaclePlaceTask)
    }
)
"""Every task class by name."""


def make_task(name: str) -> Task:
    """Build a task with its default options.

    Raises:
        ValueError: If no task has that name.
    """
    try:
        task = TASKS[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}; available tasks: {sorted(TASKS)}.") from None
    return task()  # outside the `try`: a KeyError inside a constructor is a bug, not an unknown name
