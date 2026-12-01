# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Small rotation helpers shared by the perturbation families."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from benchtop_sim.geometry import FloatArray

__all__ = ["axis_angle_quat", "random_unit_vector", "rotate_quat"]


def random_unit_vector(rng: np.random.Generator, dims: int = 3) -> FloatArray:
    """Draw a direction uniformly from the unit sphere (or circle, for `dims=2`)."""
    while True:
        v = rng.normal(size=dims)
        norm = float(np.linalg.norm(v))
        if norm > 1e-9:  # noqa: PLR2004  (a zero draw has probability ~0; redraw rather than divide by it)
            return np.asarray(v / norm, dtype=np.float64)


def axis_angle_quat(axis: FloatArray, angle_rad: float) -> FloatArray:
    """Unit quaternion `(w, x, y, z)` of a rotation by `angle_rad` about the unit vector `axis`."""
    half = angle_rad / 2.0
    return np.array(
        [math.cos(half), *(math.sin(half) * np.asarray(axis, dtype=np.float64))], dtype=np.float64
    )


def rotate_quat(rotation: FloatArray, quat: FloatArray) -> FloatArray:
    """Return `rotation * quat`, normalised: `quat` rotated by `rotation` in the parent frame."""
    out = np.empty(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, np.asarray(rotation, dtype=np.float64), np.asarray(quat, dtype=np.float64))
    return np.asarray(out / np.linalg.norm(out), dtype=np.float64)
