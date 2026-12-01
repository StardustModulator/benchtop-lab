# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`action_noise`: add Gaussian noise to every joint target the policy sends.

Each episode draws one noise level `sigma` (a standard deviation in degrees) from the severity's band; every
step then adds independent zero-mean Gaussian noise of that size to each joint target, like a servo that
settles a little off its command. The gripper's jaw angle gets the same `sigma` in degrees, which in LeRobot
units (0 to 100 for closed to open) is `GRIPPER_UNITS_PER_DEG × sigma` (about 0.91 per degree).

| Severity | `sigma`, arm joints | `sigma`, gripper (0–100 scale) |
| --- | --- | --- |
| 1 | 0.25–0.5° | 0.23–0.45 |
| 2 | 0.5–1.0° | 0.45–0.91 |
| 3 | 1.0–2.0° | 0.91–1.8 |

Calibration: severity 1 is about the jitter of a hobby servo settling on its target, and severity 3 is
enough to spoil an open-loop grasp of a 3 cm cube. The test-only oracles of `pick_lift`, `push`,
`pick_place` and `sort` solve 18–20, 14–17 and 7–13 of 20 seeds at severities 1, 2 and 3 (all 20
nominally); `tests/test_perturbations_oracles.py` pins these numbers.

A target beyond a joint limit is first clipped to the limit (a servo commanded past its stop sits at the
stop), then noised; the environment clips the noisy target to the limits again, so a target at or beyond a
limit is only ever pushed back inside, never stuck there without noise. The noise comes from its own
generator, split off the episode's `perturbation` stream, so it is the same for the same seed and actions.
"""

from __future__ import annotations

import math
from typing import ClassVar, Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.perturbations.base import Band, Perturbation
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.units import CTRL_MAX, CTRL_MIN, LEROBOT_MAX, LEROBOT_MIN

__all__ = ["ACTION_NOISE_BANDS", "GRIPPER_UNITS_PER_DEG", "ActionNoise"]

ACTION_NOISE_BANDS: Final[dict[int, Band]] = {1: Band(0.25, 0.5), 2: Band(0.5, 1.0), 3: Band(1.0, 2.0)}
"""Per severity: the band of the noise's standard deviation, in degrees."""

GRIPPER_UNITS_PER_DEG: Final[float] = 100.0 / math.degrees(float(CTRL_MAX[-1] - CTRL_MIN[-1]))
"""LeRobot gripper units (0 to 100 over the jaw's range) per degree of jaw angle."""

_SCALE: Final[npt.NDArray[np.float64]] = np.array([1.0] * (NUM_JOINTS - 1) + [GRIPPER_UNITS_PER_DEG])


class ActionNoise(Perturbation):
    """Add Gaussian noise to each joint target (see the module docstring for the bands).

    `params` after a reset: `sigma_deg` (the episode's standard deviation, degrees).

    Examples:
        >>> ActionNoise(severity=2).spec
        'action_noise:2'
    """

    family: ClassVar[str] = "action_noise"

    def __init__(self, severity: int = 1) -> None:
        super().__init__(severity)
        self._sigma = 0.0
        self._noise: np.random.Generator | None = None

    def reset(self, rng: np.random.Generator) -> None:
        """Draw this episode's noise level and split off the generator the step noise comes from."""
        super().reset(rng)
        self._sigma = ACTION_NOISE_BANDS[self.severity].draw(rng)
        self._noise = rng.spawn(1)[0]
        self._params.update(sigma_deg=self._sigma)

    def apply_step(self, action: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return `action` clipped to the joint range plus fresh noise (a new array; `action` is unchanged).

        Raises:
            RuntimeError: If `reset()` has not been called (there is no noise level yet).
        """
        if self._noise is None:
            raise RuntimeError(
                f"{self!r}.apply_step() before reset(): the noise level is drawn per episode. "
                "Pass the perturbation to BenchtopEnv, which resets it, or call reset(rng) first."
            )
        target = np.clip(action, LEROBOT_MIN, LEROBOT_MAX)
        return target + self._noise.normal(0.0, self._sigma, NUM_JOINTS) * _SCALE
