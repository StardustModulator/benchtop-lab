# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Damped-least-squares inverse kinematics with joint limits and restarts (P1, chapters 4 and 5)."""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt

from p1.kinematics import LOWER_DEG, UPPER_DEG, fk, frames, jacobian

Array = npt.NDArray[np.float64]

TOLERANCE_M: Final = 1e-4
"""Stop when the TCP is this close to the target, metres (0.1 mm)."""
ROTATION_TOLERANCE_RAD: Final = 1e-3
"""With a rotation target, also stop only when the orientation error is this small, radians."""
ROTATION_WEIGHT: Final = 0.1
"""Metres of position error that weigh as much as one radian of orientation error."""
DAMPING: Final = 0.02
"""The damping lambda, metres per radian (the units of the Jacobian's singular values)."""
MAX_STEP_DEG: Final = 15.0
"""The largest change of any joint in one step, degrees: keeps a step near a singularity small."""
MAX_ITERATIONS: Final = 150
"""Steps per attempt."""
RESTARTS: Final = 10
"""Extra attempts from random starts when the first one does not converge."""
SEED: Final = 0
"""Seed of the restarts, so the same target always gives the same answer."""


def _check(name: str, value: npt.ArrayLike, shape: tuple[int, ...]) -> Array:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"`{name}` must be finite numbers of shape {shape}, got {value!r}")
    return array


def _errors(q_deg: Array, target_m: Array, rotation: Array | None) -> tuple[Array, Array, float, float]:
    """The stacked error and Jacobian at `q_deg`, and the position (m) and orientation (rad) errors."""
    position_error = target_m - fk(q_deg)
    jac = jacobian(q_deg)
    if rotation is None:
        return position_error, jac, float(np.linalg.norm(position_error)), 0.0
    tcp, joints = frames(q_deg)
    # e_R = 1/2 sum_i r_i x r_i*: zero when the TCP's axes match the wanted ones, else along the turn axis.
    turn = 0.5 * sum(np.cross(tcp[:3, i], rotation[:, i]) for i in range(3))
    cosine = (float(np.trace(tcp[:3, :3].T @ rotation)) - 1.0) / 2.0  # the angle between the two frames
    angle = math.acos(min(1.0, max(-1.0, cosine)))
    rotation_jac = np.column_stack([frame[:3, 2] for frame in joints])  # each joint's axis, base frame
    error = np.concatenate([position_error, ROTATION_WEIGHT * turn])
    stacked = np.vstack([jac, ROTATION_WEIGHT * rotation_jac])
    return error, stacked, float(np.linalg.norm(position_error)), angle


def _cost(position_m: float, angle_rad: float) -> float:
    return position_m + ROTATION_WEIGHT * angle_rad


def _attempt(target_m: Array, start_deg: Array, rotation: Array | None) -> tuple[Array, float, bool]:
    """One solve from `start_deg`: the best angles it reached, their cost, and whether it converged."""
    q = np.clip(start_deg, LOWER_DEG, UPPER_DEG)
    best_q, best_cost = q, math.inf
    for _ in range(MAX_ITERATIONS):
        error, jac, position, angle = _errors(q, target_m, rotation)
        cost = _cost(position, angle)
        if cost < best_cost:
            best_q, best_cost = q, cost
        if position <= TOLERANCE_M and angle <= ROTATION_TOLERANCE_RAD:
            return q, cost, True
        rows = len(error)
        step = np.degrees(jac.T @ np.linalg.solve(jac @ jac.T + DAMPING**2 * np.eye(rows), error))
        largest = float(np.max(np.abs(step)))
        if largest > MAX_STEP_DEG:
            step *= MAX_STEP_DEG / largest
        moved = np.clip(q + step, LOWER_DEG, UPPER_DEG)
        if np.array_equal(moved, q):  # pinned against a limit: no step changes anything
            break
        q = moved
    return best_q, best_cost, False


def ik(target_m: npt.ArrayLike, start_deg: npt.ArrayLike, rotation: npt.ArrayLike | None = None) -> Array:
    """Five arm angles whose TCP reaches `target_m`, starting the search from `start_deg` (chapter 4).

    Args:
        target_m: The target TCP position in metres in the base frame, shape `(3,)`.
        start_deg: The first guess, five angles in degrees.
        rotation: Optional wanted TCP orientation, a 3 x 3 matrix whose columns are the TCP's x, y and z
            axes in the base frame (chapter 5's top-down grasp).

    Returns:
        Five angles in degrees inside the joint limits: a converged solution, or the best attempt.
    """
    target = _check("target_m", target_m, (3,))
    start = _check("start_deg", start_deg, (5,))
    wanted = None if rotation is None else _check("rotation", rotation, (3, 3))
    rng = np.random.default_rng(SEED)
    best_q, best_cost = np.clip(start, LOWER_DEG, UPPER_DEG), math.inf
    for attempt in range(RESTARTS + 1):
        guess = start if attempt == 0 else rng.uniform(LOWER_DEG, UPPER_DEG)
        q, cost, converged = _attempt(target, guess, wanted)
        if converged:
            return q
        if cost < best_cost:
            best_q, best_cost = q, cost
    return best_q
