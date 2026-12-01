# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`lighting`: change the intensity, direction and colour of the scene's light.

Each episode draws three numbers from the severity's bands:

- an **intensity gain** that scales every light (and MuJoCo's headlight, which supplies the ambient term),
  brighter or darker with equal probability: `gain = exp(±m)`;
- a **tilt**: every scene light turns by the same angle about one random horizontal axis, so the shadows
  move but the lights still shine down onto the table;
- a **colour tint** `t`: red gains `1 + t` and blue `1 − t` (warm light, `t > 0`) or the reverse (cool).

| Severity | Gain (`m`, natural log) | Tilt | Tint |
| --- | --- | --- | --- |
| 1 | 0.10–0.25 (×0.78–0.90 or ×1.11–1.28) | 5–15° | 0.03–0.08 |
| 2 | 0.25–0.45 (×0.64–0.78 or ×1.28–1.57) | 15–30° | 0.08–0.15 |
| 3 | 0.45–0.70 (×0.50–0.64 or ×1.57–2.01) | 30–45° | 0.15–0.25 |

Lighting changes only how the scene looks: geometry, cameras and physics are untouched.
"""

from __future__ import annotations

import math
from typing import ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.perturbations._rotation import axis_angle_quat
from benchtop_sim.perturbations.base import Band, Perturbation

__all__ = ["LIGHTING_BANDS", "Lighting"]

LIGHTING_BANDS: Final[dict[int, tuple[Band, Band, Band]]] = {
    1: (Band(0.10, 0.25), Band(5.0, 15.0), Band(0.03, 0.08)),
    2: (Band(0.25, 0.45), Band(15.0, 30.0), Band(0.08, 0.15)),
    3: (Band(0.45, 0.70), Band(30.0, 45.0), Band(0.15, 0.25)),
}
"""Per severity: (log intensity gain, tilt in degrees, colour tint)."""


class Lighting(Perturbation):
    """Scale, tilt and tint the scene's lights (see the module docstring for the severity bands).

    `params` after a reset: `intensity_gain` (multiplier), `tilt_deg`, `tilt_axis_deg` (azimuth of the
    horizontal tilt axis) and `tint` (positive is warmer).

    Examples:
        >>> Lighting(severity=2).spec
        'lighting:2'
    """

    family: ClassVar[str] = "lighting"
    model_fields: ClassVar[tuple[str, ...]] = (
        "light_dir",
        "light_ambient",
        "light_diffuse",
        "light_specular",
        "vis.headlight.ambient",
        "vis.headlight.diffuse",
        "vis.headlight.specular",
    )

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Draw a gain, tilt and tint and apply them to every light."""
        del data
        gain_band, tilt_band, tint_band = LIGHTING_BANDS[self.severity]
        gain = math.exp(gain_band.draw(rng) * (1.0 if rng.random() < 0.5 else -1.0))  # noqa: PLR2004
        tilt_deg = tilt_band.draw(rng)
        azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
        tint = tint_band.draw(rng) * (1.0 if rng.random() < 0.5 else -1.0)  # noqa: PLR2004

        colour = gain * np.array([1.0 + tint, 1.0, 1.0 - tint])
        for name in ("light_ambient", "light_diffuse"):
            getattr(model, name)[:] *= colour
        model.light_specular[:] *= gain
        headlight = model.vis.headlight
        headlight.ambient[:] *= colour
        headlight.diffuse[:] *= colour
        headlight.specular[:] *= gain

        axis = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, axis_angle_quat(axis, math.radians(tilt_deg)))
        tilted = model.light_dir @ rotation.reshape(3, 3).T
        model.light_dir[:] = tilted / np.linalg.norm(tilted, axis=1, keepdims=True)

        self._params.update(
            intensity_gain=gain,
            tilt_deg=tilt_deg,
            tilt_axis_deg=math.degrees(azimuth),
            tint=tint,
        )
