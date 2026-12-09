# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Which six cases a learner gets, under which labels (PLAN §5.3 P7: "for each of 6 assigned cases").

The assignment is a pure function of the learner's seed. Faults are ranked by a SHA-256 digest of the seed
and the fault id, not by a random generator, so the answer key for a seed never changes with the NumPy
version: a checker written later reproduces it exactly. Each case also gets its own block of `train` seeds
for its demonstrations, so two cases never share an episode (comparing them would give the faults away).
"""

import hashlib
from dataclasses import dataclass
from typing import Final

from benchtop_lab.clinic.faults import FAULTS, Fault

__all__ = ["CASES_PER_LEARNER", "SEED_BLOCK", "AssignedCase", "assign", "case_digest"]

CASES_PER_LEARNER: Final = 6
SEED_BLOCK: Final = 1_000
"""Train seeds reserved for each case's demonstrations (failed attempts use up seeds too)."""
_BLOCKS: Final = 99
"""Seed blocks in the `train` split's first 99,000 seeds (it has 100,000)."""
_MAX_SEED: Final = 2**63 - 1


@dataclass(frozen=True, slots=True)
class AssignedCase:
    """One case of a learner's assignment.

    Attributes:
        label: What the learner sees, `case-1` … `case-6`; it says nothing about the fault.
        number: The case's number, 1–6.
        fault: What is wrong (kept from the learner; the answer key).
        seed: The learner's seed the assignment came from.
        vision: Whether the assignment includes the optional vision case.
        first_seed: The first `train` seed its demonstrations are drawn from.
    """

    label: str
    number: int
    fault: Fault
    seed: int
    vision: bool
    first_seed: int


def _rank(seed: int, name: str) -> bytes:
    return hashlib.sha256(f"benchtop-clinic/v1/{seed}/{name}".encode()).digest()


def case_digest(seed: int, label: str) -> int:
    """A stable 64-bit number for one case of one seed, to seed that case's own random draws."""
    return int.from_bytes(_rank(seed, label)[:8], "big")


def assign(seed: int, *, vision: bool = False) -> tuple[AssignedCase, ...]:
    """The six cases for a learner's seed.

    Args:
        seed: The learner's seed (a non-negative integer; an instructor hands one to each learner).
        vision: Include the optional vision case (`camera-moved`) as one of the six. Without it the six come
            from the eight state-based faults.

    Returns:
        The cases in label order. The same seed and `vision` always give the same cases, labels and seeds.

    Raises:
        ValueError: If `seed` is negative or too large for a 64-bit seed.
    """
    if isinstance(seed, bool) or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"A clinic seed is a whole number from 0 to {_MAX_SEED}, got {seed!r}.")
    state = sorted(
        (f for f in FAULTS.values() if f.assigned and not f.vision), key=lambda f: _rank(seed, f.id)
    )
    chosen = (
        [*state[: CASES_PER_LEARNER - 1], FAULTS["camera-moved"]] if vision else state[:CASES_PER_LEARNER]
    )
    ordered = sorted(chosen, key=lambda f: _rank(seed, f"order/{f.id}"))
    blocks = sorted(range(_BLOCKS), key=lambda b: _rank(seed, f"block/{b}"))[:CASES_PER_LEARNER]
    return tuple(
        AssignedCase(
            label=f"case-{number}",
            number=number,
            fault=fault,
            seed=seed,
            vision=vision,
            first_seed=block * SEED_BLOCK,
        )
        for number, (fault, block) in enumerate(zip(ordered, blocks, strict=True), start=1)
    )
