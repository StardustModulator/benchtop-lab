# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The per-instruction confusion matrix of a `sort` suite: which cube ended in the box for which instruction.

A row is the cube the instruction named (`EpisodeRecord.named_object`); a column is a cube that was in the box
when the episode ended (`EpisodeMetrics.objects_in_box`), plus a `nothing` column for an empty box. A policy
that follows the instruction fills the diagonal; one that ignores the words puts the same column in every row;
one that confuses two colours swaps their cells. An episode that ends with two cubes in the box counts in both
columns, so a row's cells can add up to more than its episodes (PLAN §5.3 P6, ADR-057).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_grade.models import EpisodeRecord

__all__ = ["ConfusionMatrix", "ConfusionRow", "confusion_matrix"]

OBJECTS: Final[tuple[str, ...]] = ("red", "green", "blue", "yellow")
"""Rows and columns in scene order: `benchtop_sim.tasks.sort.SORT_COLOURS` (a test keeps them equal), spelled
out so that rendering a report does not import the simulator."""


@dataclass(frozen=True, slots=True)
class ConfusionRow:
    """The episodes whose instruction named one cube.

    Attributes:
        named: The cube the instruction named, e.g. `red`.
        episodes: How many episodes named it.
        successes: How many of them succeeded (that cube placed, and no other in the box).
        in_box: For each cube of `ConfusionMatrix.objects`, the episodes that ended with it in the box.
        empty: Episodes that ended with the box empty.
        wrong: Episodes that ended with at least one *other* cube in the box.
    """

    named: str
    episodes: int
    successes: int
    in_box: tuple[int, ...]
    empty: int
    wrong: int

    @property
    def correct(self) -> int:
        """Episodes that ended with the named cube in the box (with or without another one)."""
        return self.in_box[OBJECTS.index(self.named)] if self.named in OBJECTS else 0


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    """A suite's confusion matrix (see the module docstring).

    Attributes:
        objects: The column (and row) order.
        rows: One row per cube, in `objects` order, including cubes no episode named (`episodes == 0`).
        episodes: Episodes counted.
    """

    objects: tuple[str, ...]
    rows: tuple[ConfusionRow, ...]
    episodes: int


def confusion_matrix(episodes: Sequence[EpisodeRecord]) -> ConfusionMatrix | None:
    """Count, for each named cube, which cubes ended in the box.

    Args:
        episodes: One suite's episodes (or any subset, e.g. one policy's).

    Returns:
        The matrix, or `None` when no episode records both a named cube and the box's contents (any task
        but `sort`, or a `results.json` written before these fields existed).

    Examples:
        >>> from benchtop_grade.models import EpisodeMetrics, EpisodeRecord
        >>> blind = EpisodeRecord(
        ...     seed=1,
        ...     success=False,
        ...     stage_reached="reach",
        ...     steps=450,
        ...     named_object="blue",
        ...     metrics=EpisodeMetrics(objects_in_box=["red"]),
        ... )
        >>> matrix = confusion_matrix([blind])
        >>> blue = matrix.rows[2]
        >>> blue.named, blue.episodes, blue.in_box, blue.empty, blue.correct, blue.wrong
        ('blue', 1, (1, 0, 0, 0), 0, 0, 1)
    """
    counted = [e for e in episodes if e.named_object in OBJECTS and e.metrics.objects_in_box is not None]
    if not counted:
        return None
    rows = []
    for named in OBJECTS:
        group = [e for e in counted if e.named_object == named]
        contents = [e.metrics.objects_in_box or [] for e in group]
        rows.append(
            ConfusionRow(
                named=named,
                episodes=len(group),
                successes=sum(e.success for e in group),
                in_box=tuple(sum(cube in inside for inside in contents) for cube in OBJECTS),
                empty=sum(not inside for inside in contents),
                wrong=sum(any(cube != named for cube in inside) for inside in contents),
            )
        )
    return ConfusionMatrix(objects=OBJECTS, rows=tuple(rows), episodes=len(counted))
