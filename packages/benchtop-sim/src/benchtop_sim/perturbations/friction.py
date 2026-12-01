# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`friction`: make every contact more slippery or more grippy.

Each episode draws one **friction gain** `g` (`g = exp(±m)`, `m` drawn from `FRICTION_BANDS`, lower or higher
with equal probability) and multiplies the sliding, torsional and rolling friction coefficients of every
geom by it.

| Severity | Friction gain | Cube-on-table sliding friction (nominal 1.0) |
| --- | --- | --- |
| 1 | ×1.15–1.30 or ×0.77–0.87 | 1.15–1.30 or 0.77–0.87 |
| 2 | ×1.30–1.60 or ×0.63–0.77 | 1.30–1.60 or 0.63–0.77 |
| 3 | ×1.60–2.20 or ×0.45–0.63 | 1.60–2.20 or 0.45–0.63 |

Why every geom: MuJoCo gives a contact the friction of whichever of its two geoms has the higher
`priority`, or the larger of the two when they tie, so scaling only the cube would leave a cube–finger
contact unchanged whenever the finger is grippier. Scaling every geom (and every explicit contact pair)
scales the friction of **every contact** by exactly `g`, the same as moving the whole bench to surfaces
with a different grip.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Final

from benchtop_sim.perturbations.base import Band, Perturbation, signed_gain

if TYPE_CHECKING:
    import mujoco
    import numpy as np

__all__ = ["FRICTION_BANDS", "Friction"]

FRICTION_BANDS: Final[dict[int, Band]] = {
    1: Band(math.log(1.15), math.log(1.3)),
    2: Band(math.log(1.3), math.log(1.6)),
    3: Band(math.log(1.6), math.log(2.2)),
}
"""Per severity: the band of `m` in the friction gain `exp(±m)`."""


class Friction(Perturbation):
    """Scale every contact friction coefficient by one gain (see the module docstring for the bands).

    Joint friction (`dof_frictionloss`, the servos' own) is not a contact property and is left alone.

    `params` after a reset: `friction_gain` (multiplier).

    Examples:
        >>> Friction(severity=1).spec
        'friction:1'
    """

    family: ClassVar[str] = "friction"
    model_fields: ClassVar[tuple[str, ...]] = ("geom_friction", "pair_friction")

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Draw a friction gain and scale every geom's and contact pair's friction by it."""
        del data
        gain = signed_gain(FRICTION_BANDS[self.severity], rng)
        model.geom_friction[:] *= gain
        model.pair_friction[:] *= gain
        self._params.update(friction_gain=gain)
