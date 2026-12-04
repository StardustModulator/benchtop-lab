# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Noise injected into a demonstration's executed actions, DART-style (Laskey et al., 2017).

A behavior-cloning policy only ever sees states on the expert's own path, so its first small mistake takes
it somewhere no demonstration went (covariate shift). Disturbing the expert while it records fixes that at
the source: the arm *executes* the expert's joint target plus noise, so it drifts off the planned path, and
the frame stores the expert's *clean* target as the action, so the dataset shows how to get back. The noise
is a stationary first-order autoregressive process per arm joint (correlated in time, so the arm actually
drifts instead of averaging white noise away); the gripper is never disturbed.

Examples:
    >>> noise = ActionNoise(std_deg=1.0, correlation=0.9)
    >>> a, b = noise.sequence(seed=3), noise.sequence(seed=3)
    >>> bool((a.next() == b.next()).all())  # the same seed gives the same disturbance
    True
    >>> float(a.next()[5])  # the gripper is never disturbed
    0.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.rng import check_seed
from benchtop_sim.so101 import NUM_JOINTS

__all__ = ["NOISE_STREAM", "ActionNoise", "NoiseSequence"]

NOISE_STREAM: Final = 0xDA27
"""Second entropy word of the noise generator's seed (`SeedSequence([seed, NOISE_STREAM])`), which keeps it
apart from the episode's own streams (`RngStreams`). Changing it changes every noisy recording."""
ARM_JOINTS: Final = NUM_JOINTS - 1
"""Disturbed joints: every joint but the gripper (the last one)."""


@dataclass(frozen=True, slots=True)
class ActionNoise:
    """How much to disturb the executed joint targets of a demonstration.

    Attributes:
        std_deg: Standard deviation of the disturbance of each arm joint, degrees (0 turns it off).
        correlation: Step-to-step correlation of the disturbance, in [0, 1): 0 is white noise, 0.9 a drift
            that lasts about ten steps (a third of a second at 30 fps).

    Raises:
        ValueError: If `std_deg` is negative or not finite, or `correlation` is outside [0, 1).
    """

    std_deg: float = 0.0
    correlation: float = 0.9

    def __post_init__(self) -> None:
        if not (math.isfinite(self.std_deg) and self.std_deg >= 0.0):
            raise ValueError(f"ActionNoise.std_deg must be a finite number >= 0 degrees, got {self.std_deg}.")
        if not (math.isfinite(self.correlation) and 0.0 <= self.correlation < 1.0):
            raise ValueError(f"ActionNoise.correlation must be in [0, 1), got {self.correlation}.")

    @property
    def active(self) -> bool:
        """Whether this disturbs anything (`std_deg > 0`)."""
        return self.std_deg > 0.0

    def sequence(self, seed: int) -> NoiseSequence:
        """The disturbance of one episode, from its own generator derived from the episode `seed`.

        Raises:
            ValueError: If `seed` is not a valid episode seed.
        """
        rng = np.random.default_rng(np.random.SeedSequence([check_seed(seed), NOISE_STREAM]))
        return NoiseSequence(self, rng)


class NoiseSequence:
    """One episode's disturbance: call `next` once per control step.

    The first value is drawn from the stationary distribution, so every step has standard deviation
    `std_deg` per arm joint.

    Args:
        noise: The settings.
        rng: The episode's noise generator.
    """

    def __init__(self, noise: ActionNoise, rng: np.random.Generator) -> None:
        self._noise = noise
        self._rng = rng
        self._state: npt.NDArray[np.float64] | None = None

    def next(self) -> npt.NDArray[np.float64]:
        """The disturbance of the next step: six numbers, degrees, the gripper's always 0."""
        std, rho = self._noise.std_deg, self._noise.correlation
        draw = self._rng.standard_normal(ARM_JOINTS) * std
        if self._state is None:
            self._state = draw
        else:
            self._state = rho * self._state + math.sqrt(1.0 - rho * rho) * draw
        out = np.zeros(NUM_JOINTS, dtype=np.float64)
        out[:ARM_JOINTS] = self._state
        return out
