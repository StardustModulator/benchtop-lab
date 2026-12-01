# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`latency`: the arm receives every action a few control steps late.

With a delay of `k` steps, the action sent at step `t` reaches the arm at step `t + k`; until the first action
arrives, the arm holds the joint targets it started the episode with. At 30 fps one step is 33 ms.

| Severity | Delay | At 30 fps |
| --- | --- | --- |
| 1 | 1 step | 33 ms |
| 2 | 2 steps | 67 ms |
| 3 | 3 steps | 100 ms |

The delay is fixed per severity (no randomness), so an episode under latency is exactly the nominal
episode with the actions shifted `k` steps later. Actions still in flight when the episode ends are dropped.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.perturbations.base import Perturbation
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.units import ctrl_to_lerobot

if TYPE_CHECKING:
    import mujoco

__all__ = ["LATENCY_STEPS", "Latency"]

LATENCY_STEPS: Final[dict[int, int]] = {1: 1, 2: 2, 3: 3}
"""Per severity: the delay, in control steps."""


class Latency(Perturbation):
    """Deliver each action `LATENCY_STEPS[severity]` control steps late (see the module docstring).

    `params` after a reset: `delay_steps`.

    Examples:
        >>> Latency(severity=3).delay_steps
        3
    """

    family: ClassVar[str] = "latency"

    def __init__(self, severity: int = 1) -> None:
        super().__init__(severity)
        self._in_flight: deque[npt.NDArray[np.float64]] = deque()
        self._hold: npt.NDArray[np.float64] | None = None

    @property
    def delay_steps(self) -> int:
        """How many control steps late each action arrives."""
        return LATENCY_STEPS[self.severity]

    def reset(self, rng: np.random.Generator) -> None:
        """Drop every action still in flight and forget the held targets."""
        super().reset(rng)
        self._in_flight.clear()
        self._hold = None
        self._params.update(delay_steps=self.delay_steps)

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Remember the joint targets the episode starts with: the arm holds them until the first action.

        They are kept in LeRobot units, like actions, so the held targets go through the same conversion as
        every action (and may differ from the initial `ctrl` by a rounding error).
        """
        del model, rng
        self._hold = ctrl_to_lerobot(data.ctrl[:NUM_JOINTS])

    def apply_step(self, action: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Queue `action` and return the one sent `delay_steps` steps ago (or the held targets).

        Without `apply_model` (outside an environment) the first action stands in for the held targets.
        """
        sent = np.array(action, dtype=np.float64)  # a copy: the caller may reuse its array
        if self._hold is None:
            self._hold = sent.copy()
        self._in_flight.append(sent)
        if len(self._in_flight) > self.delay_steps:
            return self._in_flight.popleft()
        return self._hold.copy()
