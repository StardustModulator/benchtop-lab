# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Seed splits: which episode seeds are for training, for validation and for the exam (PLAN §6.4).

The 63-bit seed space is cut into three blocks that never overlap, so the splits are disjoint by
construction rather than by bookkeeping:

| Split | Seeds | Used for |
| --- | --- | --- |
| `train` | `0 ...` (`train_size` seeds) | generating demonstrations, training |
| `val` | `1_000_000_000 ...` (`val_size` seeds) | the learner's own evaluation |
| `exam` | `2**62 ... 2**63 - 1`, derived from a salt | grading |

Exam seeds are a deterministic function of a project salt, the task name and an index (SHA-256), so a rubric
names its exam with one string and anybody can reproduce it. Since everything is open source this guards
against *accidental* overfitting to the exam, not against cheating; the report card records the split.

Examples:
    >>> splits = SeedSplits()
    >>> splits.train("reach")[:3]
    range(0, 3)
    >>> splits.split_of(splits.exam("reach", salt="p0-2026", n=1)[0])
    'exam'
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from typing import Final, Literal

from benchtop_sim.rng import MAX_SEED

__all__ = ["EXAM_START", "SPLITS", "VAL_START", "SeedSplits", "Split"]

Split = Literal["train", "val", "exam"]
SPLITS: Final[tuple[Split, ...]] = ("train", "val", "exam")
"""Every split, in a fixed order."""

VAL_START: Final[int] = 1_000_000_000
"""The first validation seed; train seeds are below it."""
EXAM_START: Final[int] = 2**62
"""The first seed of the exam block, which runs to `MAX_SEED` (`2**63 - 1`)."""
_EXAM_SPAN: Final[int] = MAX_SEED - EXAM_START + 1
_EXAM_DOMAIN: Final[bytes] = b"benchtop-exam-seeds-v1"
_MAX_EXAM: Final[int] = 1_000_000


def _is_int(value: object) -> bool:
    """Whether a value is a real integer (`bool` is an `int` subclass but not a seed or a count)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _field(value: bytes) -> bytes:
    """One length-prefixed field of the exam-seed hash input."""
    return len(value).to_bytes(8, "big") + value


def _check_name(kind: str, value: object) -> str:
    if not (isinstance(value, str) and value.strip()):
        raise ValueError(f"SeedSplits: the {kind} must be a non-empty string, got {value!r}.")
    return value


@dataclass(frozen=True, slots=True)
class SeedSplits:
    """The train, val and exam seeds of every task.

    Attributes:
        train_size: Number of train seeds (`0` to `train_size - 1`); at most `VAL_START`.
        val_size: Number of val seeds (from `VAL_START`); at most `VAL_START`, so val stays below the exam.

    Raises:
        ValueError: If a size is not a positive integer within its block.
    """

    train_size: int = 100_000
    val_size: int = 10_000

    def __post_init__(self) -> None:
        for name in ("train_size", "val_size"):
            value = getattr(self, name)
            if not _is_int(value) or not 0 < value <= VAL_START:
                raise ValueError(
                    f"SeedSplits: `{name}` must be an integer in [1, {VAL_START:_}], got {value!r}."
                )

    def train(self, task: str) -> range:
        """Seeds for demonstrations and training. The same numbers for every task (tasks differ anyway)."""
        _check_name("task name", task)
        return range(self.train_size)

    def val(self, task: str) -> range:
        """Seeds for the learner's own evaluation, disjoint from `train`."""
        _check_name("task name", task)
        return range(VAL_START, VAL_START + self.val_size)

    def exam(self, task: str, salt: str, n: int = 100) -> list[int]:
        """The exam seeds of a task: `n` distinct seeds in the exam block, derived from `salt`.

        The same `(task, salt, n)` always gives the same list, and a longer exam extends a shorter one
        (`exam(t, s, 10)[:5] == exam(t, s, 5)`).

        Args:
            task: Task name, e.g. `"reach"`.
            salt: The project's exam salt (from its rubric).
            n: Number of seeds, 1 to 1,000,000.

        Raises:
            ValueError: If the task or salt is empty, or `n` is out of range.
        """
        _check_name("task name", task)
        _check_name("exam salt", salt)
        if not _is_int(n) or not 0 < n <= _MAX_EXAM:
            raise ValueError(f"SeedSplits.exam(): `n` must be an integer in [1, {_MAX_EXAM:_}], got {n!r}.")
        # Length-prefixed fields, so no choice of salt and task can collide with another (even with NULs).
        prefix = b"".join(_field(part) for part in (_EXAM_DOMAIN, salt.encode(), task.encode()))
        seeds: list[int] = []
        seen: set[int] = set()
        for index in itertools.count():
            digest = hashlib.sha256(prefix + _field(str(index).encode())).digest()
            seed = EXAM_START + int.from_bytes(digest[:8], "big") % _EXAM_SPAN
            if seed not in seen:
                seen.add(seed)
                seeds.append(seed)
                if len(seeds) == n:
                    break
        return seeds

    def split_of(self, seed: int) -> Split | None:
        """Which split a seed belongs to, or `None` if it is in none (e.g. a train seed beyond `train_size`).

        Every seed of the exam block counts as `exam`, whatever its salt.
        """
        if not _is_int(seed):
            raise ValueError(f"SeedSplits.split_of(): a seed must be an integer, got {seed!r}.")
        if 0 <= seed < self.train_size:
            return "train"
        if VAL_START <= seed < VAL_START + self.val_size:
            return "val"
        if EXAM_START <= seed <= MAX_SEED:
            return "exam"
        return None
