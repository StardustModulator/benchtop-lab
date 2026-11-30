# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Contact-gated grasp and release checks (PLAN §6.3).

**Grasped.** An object counts as grasped only when *both* jaws touch it (`FIXED_JAW` and `MOVING_JAW`
from `benchtop_sim.contacts`) and it is off the table: it does not touch the table top and its lowest point
is above the table surface by more than `min_clearance_m`. Pinning a cube against the table with one jaw,
balancing it on a fingertip, pushing it with the closed gripper or squeezing it while it still rests on (or
has tunnelled through) the table are therefore not grasps.

**Released.** An object is released when no collision geom of the arm touches it (`ROBOT`, the whole arm,
not only the jaws), so a cube "placed" while the wrist or the jaws still press on it does not count.

Both are pure functions of the MuJoCo state; call them after `mj_forward` or `mj_step`.

Examples:
    >>> import mujoco
    >>> from benchtop_sim.scene import ObjectSpec, SceneSpec
    >>> cube = ObjectSpec("cube", "box", (0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.0149))
    >>> model = SceneSpec(objects=(cube,)).build()
    >>> data = mujoco.MjData(model)
    >>> mujoco.mj_forward(model, data)
    >>> check = grasp_check(model, data, "cube")
    >>> check.grasped, check.on_table, released(model, data, "cube")
    (False, True, True)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from benchtop_sim.contacts import FIXED_JAW, MOVING_JAW, ROBOT, TABLE, GeomQuery, resolve, touching_geoms
from benchtop_sim.placement import lowest_point_z, object_body, table_top_z

if TYPE_CHECKING:
    import mujoco

__all__ = ["GraspCheck", "grasp_check", "is_grasped", "released"]


@dataclass(frozen=True, slots=True)
class GraspCheck:
    """Everything the grasp check looked at, for diagnostics and failure flags.

    Attributes:
        fixed_jaw: Whether the fixed jaw touches the object.
        moving_jaw: Whether the moving jaw touches the object.
        on_table: Whether the object touches the table top.
        clearance_m: Height of the object's lowest point above the table surface, metres (negative when
            part of it is below the surface, e.g. after tunnelling).
        grasped: Both jaws touch it, it does not touch the table and `clearance_m > min_clearance_m`.
    """

    fixed_jaw: bool
    moving_jaw: bool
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
) -> GraspCheck:
    """Check whether `obj` is grasped (see the module docstring), with the details.

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        obj: Name of the object's body.
        fixed_jaw: The geoms of one jaw (default: the SO-101 fixed jaw).
        moving_jaw: The geoms of the other jaw (default: the SO-101 moving jaw).
        table: The surface the object must be lifted off (default: the table top).
        min_clearance_m: How far the object's lowest point must be above the table surface.

    Raises:
        ValueError: If `obj` is not a body of the model or `min_clearance_m` is negative.
    """
    if not min_clearance_m >= 0.0:
        raise ValueError(f"grasp_check: `min_clearance_m` must be zero or more, got {min_clearance_m!r}.")
    object_body(model, obj)
    others = touching_geoms(model, data, obj)
    fixed = bool(resolve(model, fixed_jaw).mask[others].any())
    moving = bool(resolve(model, moving_jaw).mask[others].any())
    on_table = bool(resolve(model, table).mask[others].any())
    clearance = lowest_point_z(model, data, obj) - table_top_z(model, data)
    grasped = fixed and moving and not on_table and clearance > min_clearance_m
    return GraspCheck(fixed, moving, on_table, clearance, grasped)


def is_grasped(model: mujoco.MjModel, data: mujoco.MjData, obj: str, *, min_clearance_m: float = 0.0) -> bool:
    """Whether both SO-101 jaws hold `obj` and it is off the table (see `grasp_check`).

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        obj: Name of the object's body.
        min_clearance_m: How far the object's lowest point must be above the table surface.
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
        ValueError: If `obj` is not a body of the model.
    """
    object_body(model, obj)
    return not resolve(model, by).mask[touching_geoms(model, data, obj)].any()
