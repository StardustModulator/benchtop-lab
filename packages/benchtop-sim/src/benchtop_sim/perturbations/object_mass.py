# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`object_mass`: make every movable object heavier or lighter.

Each episode draws one **mass gain** `g` and multiplies the mass of every movable task object (every body
with a free joint: cubes, not the arm, the table or a fixed box) by it, heavier or lighter with equal
probability (`g = exp(±m)`, `m` drawn from `OBJECT_MASS_BANDS`). The objects keep their shape, so their
inertia scales by the same gain (a denser material, not a bigger block).

| Severity | Mass gain | A 20 g cube weighs |
| --- | --- | --- |
| 1 | ×1.2–1.5 or ×0.67–0.83 | 24–30 g or 13–17 g |
| 2 | ×1.5–2.0 or ×0.50–0.67 | 30–40 g or 10–13 g |
| 3 | ×2.0–3.0 or ×0.33–0.50 | 40–60 g or 7–10 g |

The model afterwards is the one MuJoCo would compile from a scene with those masses: the quantities the
compiler derives from masses (subtree masses, the inverse weights that scale contact softness) are
recomputed with `mujoco.mj_setConst`, on a scratch `MjData` so the episode's state is untouched, plus the two
statistics it leaves stale (`stat.meaninertia` and `stat.meanmass`), computed as the compiler does. `mj_step`
does not read those two in MuJoCo 4.0.1 (scaling both by 1000 leaves a 300-step rollout bitwise identical with
every solver); they are kept current so the model equals a recompiled one, which a test checks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.perturbations.base import Band, Perturbation, signed_gain

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["DERIVED_FIELDS", "OBJECT_MASS_BANDS", "ObjectMass", "free_bodies"]

OBJECT_MASS_BANDS: Final[dict[int, Band]] = {
    1: Band(math.log(1.2), math.log(1.5)),
    2: Band(math.log(1.5), math.log(2.0)),
    3: Band(math.log(2.0), math.log(3.0)),
}
"""Per severity: the band of `m` in the mass gain `exp(±m)`."""

DERIVED_FIELDS: Final[tuple[str, ...]] = (
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
    "dof_M0",
    "tendon_invweight0",
    "tendon_length0",
    "actuator_length0",
    "actuator_acc0",
    "cam_pos0",
    "cam_mat0",
    "cam_poscom0",
    "light_pos0",
    "light_dir0",
    "light_poscom0",
    "stat.meaninertia",
    "stat.meanmass",
    "stat.meansize",
    "stat.extent",
    "stat.center",
)
"""Every `MjModel` field `mujoco.mj_setConst` may write: the compiler's quantities derived from the model at
`qpos0`. Recomputing them after a mass change keeps the model equal to a freshly compiled one."""


def free_bodies(model: mujoco.MjModel) -> npt.NDArray[np.intp]:
    """Ids of the bodies with a free joint (the movable task objects), in body order."""
    free = np.asarray(model.jnt_type) == mujoco.mjtJoint.mjJNT_FREE
    bodies: npt.NDArray[np.intp] = np.unique(np.asarray(model.jnt_bodyid)[free]).astype(np.intp)
    return bodies


class ObjectMass(Perturbation):
    """Scale the mass and inertia of every movable object (see the module docstring for the bands).

    `params` after a reset: `mass_gain` (multiplier, the same for every object) and `objects` (how many
    bodies it applied to; 0 for a task without movable objects, such as `reach`).

    The object keeps a scratch `MjData` for its environment's model (about 15 MB), so give every environment
    its own `ObjectMass`; the scratch data is not pickled.

    Examples:
        >>> ObjectMass(severity=3).spec
        'object_mass:3'
    """

    family: ClassVar[str] = "object_mass"
    model_fields: ClassVar[tuple[str, ...]] = ("body_mass", "body_inertia", *DERIVED_FIELDS)

    def __init__(self, severity: int = 1) -> None:
        super().__init__(severity)
        self._scratch: tuple[mujoco.MjModel, mujoco.MjData] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the scratch `MjData` (tens of megabytes; rebuilt on the next reset)."""
        return {**self.__dict__, "_scratch": None}

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Draw a mass gain, scale every free body's mass and inertia, and recompute the derived fields."""
        del data  # mj_setConst works at qpos0 and overwrites the state of the MjData it gets
        gain = signed_gain(OBJECT_MASS_BANDS[self.severity], rng)
        bodies = free_bodies(model)
        if bodies.size:
            model.body_mass[bodies] *= gain
            model.body_inertia[bodies] *= gain
            mujoco.mj_setConst(model, self._scratch_data(model))
            # Two statistics the compiler computes but mj_setConst (MuJoCo 4.0) leaves stale. The step does
            # not read them in 4.0.1; they are kept current so the model equals a recompiled one.
            model.stat.meaninertia = float(np.mean(model.dof_M0))
            model.stat.meanmass = float(np.mean(model.body_mass[1:]))
        self._params.update(mass_gain=gain, objects=int(bodies.size))

    def _scratch_data(self, model: mujoco.MjModel) -> mujoco.MjData:
        if self._scratch is None or self._scratch[0] is not model:
            self._scratch = (model, mujoco.MjData(model))
        return self._scratch[1]
