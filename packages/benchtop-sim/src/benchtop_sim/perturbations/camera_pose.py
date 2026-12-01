# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`camera_pose`: move and turn the fixed scene cameras, as if a tripod had been knocked.

Each episode, every fixed scene camera (`front`, and any other camera mounted in the world) is shifted by
a random direction and turned about a random axis, independently of the other cameras. The `wrist`
camera rides on the gripper, so its mount cannot drift this way and it is left alone. The shift adds to
the environment's nominal camera jitter (`EnvConfig.camera_jitter_m`, ±1 cm per axis by default).

| Severity | Shift | Rotation |
| --- | --- | --- |
| 1 | 2–3 cm | 3–4.5° |
| 2 | 3–4 cm | 4.5–6° |
| 3 | 4–5 cm | 6–8° |

Even severity 1 moves a camera at least twice as far as the nominal jitter usually does (PLAN §6.4: ± 2 to
5 cm, ± 3 to 8°).

Camera pose changes only the scene cameras' images: lights, materials, geometry and physics are untouched.
"""

from __future__ import annotations

import math
from typing import ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.perturbations._rotation import axis_angle_quat, random_unit_vector, rotate_quat
from benchtop_sim.perturbations.base import Band, Perturbation

__all__ = ["CAMERA_POSE_BANDS", "CameraPose", "scene_camera_ids"]

CAMERA_POSE_BANDS: Final[dict[int, tuple[Band, Band]]] = {
    1: (Band(0.020, 0.030), Band(3.0, 4.5)),
    2: (Band(0.030, 0.040), Band(4.5, 6.0)),
    3: (Band(0.040, 0.050), Band(6.0, 8.0)),
}
"""Per severity: (shift in metres, rotation in degrees)."""


def scene_camera_ids(model: mujoco.MjModel) -> tuple[int, ...]:
    """Find the cameras fixed in the world (not carried by a moving body such as the gripper).

    Args:
        model: A compiled scene.

    Returns:
        Their camera ids, in model order (`front` first in every Benchtop scene).
    """
    return tuple(int(i) for i in np.flatnonzero(model.cam_bodyid == 0))


class CameraPose(Perturbation):
    """Shift and turn each fixed scene camera (see the module docstring for the severity bands).

    `params` after a reset, per camera `<name>`: `<name>.shift_m` and `<name>.rotation_deg`.

    Examples:
        >>> CameraPose(severity=3).spec
        'camera_pose:3'
    """

    family: ClassVar[str] = "camera_pose"
    model_fields: ClassVar[tuple[str, ...]] = ("cam_pos", "cam_quat")

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Shift and turn every fixed scene camera by its own random amount."""
        del data
        shift_band, rotation_band = CAMERA_POSE_BANDS[self.severity]
        for cam in scene_camera_ids(model):
            shift = shift_band.draw(rng)
            angle_deg = rotation_band.draw(rng)
            model.cam_pos[cam] += shift * random_unit_vector(rng)
            turn = axis_angle_quat(random_unit_vector(rng), math.radians(angle_deg))
            model.cam_quat[cam] = rotate_quat(turn, model.cam_quat[cam])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cam) or f"camera_{cam}"
            self._params[f"{name}.shift_m"] = shift
            self._params[f"{name}.rotation_deg"] = angle_deg
