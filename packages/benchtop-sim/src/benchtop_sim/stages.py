# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Bookkeeping for multi-step success conditions: hold windows and ordered stages.

**Hold windows.** `HoldWindow(n)` is true once a condition has held for `n` consecutive updates; a single
update without it starts the count again. Hold and resting checks use it so that passing *through* a good
state never counts (PLAN §6.3).

**Stages.** Every task names ordered stages, e.g. `("reach", "grasp", "lift", "hold")`, and reports the
furthest one reached (`info["stage"]`, the `stage_reached` metric). `StageMachine` enforces the order: a
stage is reached only when its condition holds *and* every earlier stage has already been reached, in an
earlier step or earlier in the same step. A cube knocked into the bin without ever being grasped therefore
stays at the stage before `grasp`, even though the state now looks like a placement. Stages are never
un-reached during an episode; tasks flag regressions (a drop after a grasp) themselves.

Examples:
    >>> hold = HoldWindow(3)
    >>> [hold.update(ok) for ok in (True, True, False, True, True, True)]
    [False, False, False, False, False, True]
    >>> stages = StageMachine(("reach", "grasp", "lift"))
    >>> stages.update({"reach": True, "grasp": False, "lift": True})
    'reach'
    >>> stages.update({"reach": True, "grasp": True, "lift": True})
    'lift'
    >>> dict(stages.reached_at)
    {'reach': 1, 'grasp': 2, 'lift': 2}
"""

from __future__ import annotations

import numbers
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

__all__ = ["HoldWindow", "StageMachine"]


class HoldWindow:
    """True once a condition has held for `steps` consecutive updates.

    Args:
        steps: Consecutive updates needed, at least 1.

    Raises:
        ValueError: If `steps` is not a positive integer.
    """

    __slots__ = ("_count", "steps")

    def __init__(self, steps: int) -> None:
        if not self.valid_steps(steps):
            raise ValueError(f"HoldWindow: `steps` must be a positive whole number of steps, got {steps!r}.")
        self.steps = int(steps)
        self._count = 0

    @staticmethod
    def valid_steps(steps: object) -> bool:
        """Whether `steps` is a whole number of at least 1 (`int` or a NumPy integer, not a `bool`)."""
        if isinstance(steps, bool):
            return False
        return isinstance(steps, numbers.Integral) and int(steps) >= 1

    @property
    def count(self) -> int:
        """Consecutive updates the condition has held for, up to now."""
        return self._count

    @property
    def done(self) -> bool:
        """Whether the condition has held for at least `steps` consecutive updates."""
        return self._count >= self.steps

    def reset(self) -> None:
        """Start counting from zero (call at the start of every episode)."""
        self._count = 0

    def update(self, condition: bool) -> bool:
        """Record one step and return `done`."""
        self._count = self._count + 1 if condition else 0
        return self.done


class StageMachine:
    """Tracks the furthest of a task's ordered stages reached so far (see the module docstring).

    Args:
        stages: The stage names in order, non-empty and unique.

    Attributes:
        stages: The stage names in order.

    Raises:
        ValueError: If `stages` is empty, repeats a name or contains an empty name.
    """

    __slots__ = ("_index", "_reached_at", "_step", "stages")

    def __init__(self, stages: Iterable[str]) -> None:
        given: tuple[object, ...] = tuple(stages)
        names = tuple(name for name in given if isinstance(name, str) and name)
        if not names or len(names) != len(given):
            raise ValueError(f"StageMachine: `stages` must be a non-empty sequence of names, got {given!r}.")
        if len(set(names)) != len(names):
            raise ValueError(f"StageMachine: `stages` lists a stage twice: {names!r}.")
        self.stages = names
        self._index = -1
        self._step = 0
        self._reached_at: dict[str, int] = {}

    @property
    def stage(self) -> str | None:
        """The furthest stage reached, or `None` before the first one."""
        return self.stages[self._index] if self._index >= 0 else None

    @property
    def index(self) -> int:
        """Position of `stage` in `stages`, or -1 before the first one."""
        return self._index

    @property
    def done(self) -> bool:
        """Whether the last stage has been reached."""
        return self._index == len(self.stages) - 1

    @property
    def reached_at(self) -> Mapping[str, int]:
        """For each stage reached, the update in which it was first reached (1 = the first after `reset`)."""
        return MappingProxyType(self._reached_at)

    def reached(self, stage: str) -> bool:
        """Whether `stage` has been reached.

        Raises:
            ValueError: If `stage` is not one of `stages`.
        """
        self._check_names((stage,))
        return stage in self._reached_at

    def reset(self) -> None:
        """Forget all progress (call at the start of every episode)."""
        self._index = -1
        self._step = 0
        self._reached_at = {}

    def update(self, conditions: Mapping[str, bool]) -> str | None:
        """Record one step's stage conditions and return the furthest stage reached.

        Args:
            conditions: Whether each stage's condition holds in this step. Stages left out count as
                `False`, so a task may omit stages that cannot hold yet.

        Raises:
            ValueError: If `conditions` names a stage that is not in `stages` (usually a typo).
        """
        self._check_names(conditions)
        self._step += 1
        while self._index + 1 < len(self.stages) and conditions.get(self.stages[self._index + 1], False):
            self._index += 1
            self._reached_at[self.stages[self._index]] = self._step
        return self.stage

    def _check_names(self, names: Iterable[str]) -> None:
        unknown = sorted(set(names) - set(self.stages))
        if unknown:
            raise ValueError(f"StageMachine: unknown stage(s) {unknown}; the stages are {list(self.stages)}.")
