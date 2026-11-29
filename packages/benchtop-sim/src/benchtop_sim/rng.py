# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent random streams for one episode, derived from a single seed.

Every random draw in an episode comes from one of these streams. Each stream is a `numpy.random.Generator`
(`PCG64`) seeded by its own child of `numpy.random.SeedSequence(seed)`, so the streams are statistically
independent and drawing more numbers from one never shifts another. Adding a perturbation therefore leaves
object placement, initial joints and camera jitter of the same seed untouched.

The child index of each stream is fixed by `STREAMS`; new streams are only ever appended, so existing
seeds keep their meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

__all__ = ["MAX_SEED", "STREAMS", "RngStreams", "check_seed"]

STREAMS: Final[tuple[str, ...]] = ("objects", "joints", "camera", "perturbation", "language")
"""Stream names in child-index order. Append only: reordering would change what every seed means."""

MAX_SEED: Final[int] = 2**63 - 1
"""Largest episode seed (seeds are non-negative and fit in a signed 64-bit integer, like LeRobot's)."""


@dataclass(frozen=True, slots=True)
class RngStreams:
    """The random generators of one episode, one per concern.

    Attributes:
        seed: The episode seed the streams were derived from.
        objects: Task object poses (and anything else the task samples at reset).
        joints: Initial joint noise.
        camera: Scene camera jitter.
        perturbation: Perturbation sampling (reserved for perturbations).
        language: Choice of instruction wording.

    Examples:
        >>> a = RngStreams.from_seed(7)
        >>> b = RngStreams.from_seed(7)
        >>> _ = b.perturbation.random(1000)  # using one stream more ...
        >>> bool(a.objects.random() == b.objects.random())  # ... leaves the others unchanged
        True
    """

    seed: int
    objects: np.random.Generator
    joints: np.random.Generator
    camera: np.random.Generator
    perturbation: np.random.Generator
    language: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> RngStreams:
        """Derive the streams of one episode from its seed.

        Args:
            seed: A non-negative integer up to `MAX_SEED`.

        Returns:
            Fresh generators; the same seed always gives generators in the same state.

        Raises:
            ValueError: If `seed` is not an integer in `[0, MAX_SEED]`.
        """
        seed = check_seed(seed)
        children = np.random.SeedSequence(seed).spawn(len(STREAMS))
        generators = {
            name: np.random.Generator(np.random.PCG64(child))
            for name, child in zip(STREAMS, children, strict=False)
        }
        return cls(seed=seed, **generators)


def check_seed(seed: object) -> int:
    """Return `seed` as an `int` if it is a valid episode seed.

    Args:
        seed: The candidate seed.

    Returns:
        The seed as a Python `int`.

    Raises:
        ValueError: If `seed` is not an integer (`bool` is rejected) in `[0, MAX_SEED]`.
    """
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise ValueError(
            f"An episode seed must be an integer, got {seed!r} ({type(seed).__name__}); "
            "pass e.g. `env.reset(seed=0)`."
        )
    value = int(seed)
    if not 0 <= value <= MAX_SEED:
        raise ValueError(f"An episode seed must be between 0 and 2**63 - 1, got {value}.")
    return value
