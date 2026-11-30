# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Contact-gated grasp and release checks (PLAN §6.3).

**Grasped.** An object counts as grasped only when

1. *both* jaws touch it (`FIXED_JAW` and `MOVING_JAW` from `benchtop_sim.contacts`);
2. the jaws *pinch* it: some contact of each jaw pushes the object in nearly opposite directions (the
   angle between the two contact normals is more than 135°, `MIN_PINCH_ANGLE_DEG`). Flat-sided objects
   held between the jaw faces measure 180°; a ball held off-centre measured about 140–175° in S10's
   probes, and below 135° only once it was already slipping out. A cube perched on the
   outside of the gripper, resting on the palm and leaning on the moving jaw's hinge, touches both jaws but
   is pushed the same way by both, so it is not held;
3. it is off the table: it does not touch the table top and its lowest point is more than
   `min_clearance_m` above the table's top surface.

What counts as held is therefore an object squeezed between the moving jaw and any part of the fixed jaw's
body, the palm included (`FIXED_JAW` is the whole `gripper` body). Pinning a cube against the table with
one jaw, balancing it on a fingertip, carrying it on top of the gripper, pushing it with the closed
gripper, or squeezing it while it still rests on (or has tunnelled through) the table are not grasps. An
object squeezed by both jaws while it also rests on *another object* (stacking) still counts: the check is
about the gripper holding it, not about what else it touches.

**Released.** An object is released when no collision geom of the arm touches it (`ROBOT`, the whole arm,
not only the jaws), so a cube "placed" while the wrist or the jaws still press on it does not count.

Both are pure functions of the MuJoCo state; call them after `mj_forward` or `mj_step`.

Examples:
    >>> import mujoco
    >>> from benchtop_sim.constructed import CONTACT_SCENE, grasp_in_air
    >>> model = CONTACT_SCENE.build()
    >>> data = mujoco.MjData(model)
    >>> mujoco.mj_forward(model, data)
    >>> check = grasp_check(model, data, "cube")
    >>> check.grasped, check.on_table, released(model, data, "cube")
    (False, True, True)
    >>> grasp_in_air(model, data, "cube")
    >>> check = grasp_check(model, data, "cube")
    >>> check.grasped, check.pinched, released(model, data, "cube")
    (True, True, False)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_sim.contacts import (
    FIXED_JAW,
    MOVING_JAW,
    ROBOT,
    TABLE,
    GeomQuery,
    contacts_with,
    resolve,
    touching_geoms,
)
from benchtop_sim.extent import lowest_point_z, object_body, surface_top_z

if TYPE_CHECKING:
    import mujoco

__all__ = ["MIN_PINCH_ANGLE_DEG", "GraspCheck", "grasp_check", "is_grasped", "released"]

MIN_PINCH_ANGLE_DEG: Final[float] = 135.0
"""Smallest angle between a fixed-jaw and a moving-jaw contact normal that counts as a pinch, degrees."""


@dataclass(frozen=True, slots=True)
class GraspCheck:
    """Everything the grasp check looked at, for diagnostics and failure flags.

    Attributes:
        fixed_jaw: Whether the fixed jaw touches the object.
        moving_jaw: Whether the moving jaw touches the object.
        pinched: Whether a fixed-jaw and a moving-jaw contact push it in nearly opposite directions.
        on_table: Whether the object touches the table (or the surface passed as `table`).
        clearance_m: Height of the object's lowest point above the table's top surface, metres (negative
            when part of it is below the surface, e.g. after tunnelling).
        grasped: All of: both jaws touch it, they pinch it, it does not touch the table and
            `clearance_m > min_clearance_m`.
    """

    fixed_jaw: bool
    moving_jaw: bool
    pinched: bool
    on_table: bool
    clearance_m: float
    grasped: bool

    @property
    def both_jaws(self) -> bool:
        """Whether both jaws touch the object."""
        return self.fixed_jaw and self.moving_jaw


def grasp_check(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj: str,
    *,
    fixed_jaw: GeomQuery = FIXED_JAW,
    moving_jaw: GeomQuery = MOVING_JAW,
    table: GeomQuery = TABLE,
    min_clearance_m: float = 0.0,
    min_pinch_angle_deg: float = MIN_PINCH_ANGLE_DEG,
) -> GraspCheck:
    """Check whether `obj` is grasped (see the module docstring), with the details.

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        obj: Name of the object's body.
        fixed_jaw: The geoms of one jaw (default: the SO-101 fixed jaw).
        moving_jaw: The geoms of the other jaw (default: the SO-101 moving jaw).
        table: The surface the object must be lifted off (default: the table top); the clearance is
            measured from the highest point of its geoms.
        min_clearance_m: How far the object's lowest point must be above that surface, metres.
        min_pinch_angle_deg: Smallest angle between a fixed-jaw and a moving-jaw contact normal that counts
            as a pinch, degrees (90 to 180).

    Returns:
        The details of the check; `.grasped` is the verdict.

    Raises:
        ValueError: If `obj` is not a body of the model or has no geom that can collide, a selection names
            nothing in the model, `min_clearance_m` is negative or not finite, or `min_pinch_angle_deg`
            is outside 90 to 180.
    """
    if not (math.isfinite(min_clearance_m) and min_clearance_m >= 0.0):
        raise ValueError(
            "grasp_check: `min_clearance_m` must be zero or a positive number of metres, "
            f"got {min_clearance_m!r}."
        )
    if not 90.0 <= min_pinch_angle_deg <= 180.0:  # noqa: PLR2004
        raise ValueError(
            "grasp_check: `min_pinch_angle_deg` must be between 90 and 180 degrees, "
            f"got {min_pinch_angle_deg!r}."
        )
    pinch_cos = math.cos(math.radians(min_pinch_angle_deg))
    object_body(model, obj)
    others, normals = contacts_with(model, data, obj)
    by_fixed = resolve(model, fixed_jaw).mask[others]
    by_moving = resolve(model, moving_jaw).mask[others]
    fixed, moving = bool(by_fixed.any()), bool(by_moving.any())
    pinched = fixed and moving and bool((normals[by_fixed] @ normals[by_moving].T).min() < pinch_cos)
    on_table = bool(resolve(model, table).mask[others].any())
    clearance = lowest_point_z(model, data, obj) - surface_top_z(model, data, table)
    grasped = pinched and not on_table and clearance > min_clearance_m
    return GraspCheck(fixed, moving, pinched, on_table, clearance, grasped)


def is_grasped(model: mujoco.MjModel, data: mujoco.MjData, obj: str, *, min_clearance_m: float = 0.0) -> bool:
    """Whether the SO-101 jaws pinch `obj` and it is off the table (see `grasp_check`).

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        obj: Name of the object's body.
        min_clearance_m: How far the object's lowest point must be above the table surface, metres.

    Raises:
        ValueError: As `grasp_check`.
    """
    return grasp_check(model, data, obj, min_clearance_m=min_clearance_m).grasped


def released(model: mujoco.MjModel, data: mujoco.MjData, obj: str, *, by: GeomQuery = ROBOT) -> bool:
    """Whether nothing of the arm touches `obj` (by default any collision geom of the whole arm).

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        obj: Name of the object's body.
        by: What must not touch it; pass `GRIPPER` to look at the jaws and camera mount only.

    Raises:
        ValueError: If `obj` is not a body of the model or has no geom that can collide.
    """
    object_body(model, obj)
    return not resolve(model, by).mask[touching_geoms(model, data, obj)].any()
