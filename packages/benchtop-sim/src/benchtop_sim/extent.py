# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""How far an object extends: its lowest point, the top of a surface, and shapes for containment tests.

**Heights** are exact for every primitive geom at any orientation: `geom_z_range` uses each shape's own
support function (a box's corners, a sphere's radius, the rim of a cylinder, the caps of a capsule, the
axes of an ellipsoid). Meshes and other geoms use the corners of their local bounding box, which can only
make them look larger.

**Extents** describe a geom for containment in a convex region as a set of points inflated by a radius
(`Extent`): the shape lies inside "every point, grown into a ball of that radius". This is exact for boxes
(their eight corners, radius 0), spheres (the centre, radius r) and capsules (the two cap centres, radius
r). A cylinder is the prism over a 32-gon drawn around each end cap (radius 0): its ends are exact and its
rim reaches at most 0.5 % of the radius further out (0.1 mm for a 2 cm puck). An ellipsoid is its local
bounding box (exact along its axes; only the box's corners lie outside it). Meshes and other geoms use the
corners of their local bounding box. A convex region contains the whole extent exactly when it contains
every point after shrinking by the radius, which is how `benchtop_sim.placement.in_region(..., whole=True)`
tests it.

Examples:
    >>> import mujoco
    >>> from benchtop_sim.constructed import CONTACT_SCENE
    >>> model = CONTACT_SCENE.build()
    >>> data = mujoco.MjData(model)
    >>> mujoco.mj_forward(model, data)
    >>> round(lowest_point_z(model, data, "ball"), 6), round(table_top_z(model, data), 6)
    (-0.0001, 0.0)
    >>> [(e.points.shape, e.radius, e.exact) for e in object_extents(model, data, "ball")]
    [((1, 3), 0.015, True)]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np

from benchtop_sim.builder import TABLE_GEOM
from benchtop_sim.contacts import resolve

if TYPE_CHECKING:
    import numpy.typing as npt

    from benchtop_sim.contacts import GeomQuery

__all__ = [
    "Extent",
    "geom_extent",
    "geom_z_range",
    "lowest_point_z",
    "object_body",
    "object_extents",
    "object_geoms",
    "surface_top_z",
    "table_top_z",
]

type FloatArray = npt.NDArray[np.float64]

_G = mujoco.mjtGeom
# Signs of the eight corners of a box, one corner per row.
_CORNERS: Final[FloatArray] = np.array(
    [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
)
_CORNERS.setflags(write=False)
_RIM_SIDES: Final[int] = 32
# Unit circle points of a 32-gon whose edges touch the circle, so the polygon contains it.
_ANGLES = np.arange(_RIM_SIDES) * (2.0 * math.pi / _RIM_SIDES)
_RIM: Final[FloatArray] = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=1) / math.cos(
    math.pi / _RIM_SIDES
)
_RIM.setflags(write=False)


@dataclass(frozen=True, slots=True, eq=False)
class Extent:
    """One geom as points grown by a radius: the geom lies within `radius` of the points' convex hull.

    Attributes:
        points: World positions, shape `(k, 3)`.
        radius: Inflation radius, metres (0 for boxes and bounding boxes).
        exact: `True` when the extent is the shape itself (box, sphere, capsule), `False` when it encloses
            the shape with a little room (cylinder, ellipsoid, mesh and other geoms; module docstring).
    """

    points: FloatArray
    radius: float
    exact: bool


def object_body(model: mujoco.MjModel, obj: str) -> int:
    """The body id of the object named `obj`.

    Args:
        model: The compiled model.
        obj: Name of the object's body.

    Raises:
        ValueError: If the model has no body of that name.
    """
    index = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj))
    if index < 0:
        raise ValueError(
            f"No object (body) named {obj!r} in this model. Check the object names in the task's SceneSpec."
        )
    return index


def object_geoms(model: mujoco.MjModel, obj: str) -> npt.NDArray[np.intp]:
    """The ids of all geoms attached to the object's body, visual ones included.

    Args:
        model: The compiled model.
        obj: Name of the object's body.

    Raises:
        ValueError: If `obj` is not a body, or the body has no geoms.
    """
    geoms = np.flatnonzero(model.geom_bodyid == object_body(model, obj))
    if geoms.size == 0:
        raise ValueError(f"Object {obj!r} has no geoms, so it has no extent to measure.")
    return np.asarray(geoms, dtype=np.intp)


def _axes(data: mujoco.MjData, geom: int) -> FloatArray:
    return np.asarray(data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)


def geom_extent(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> Extent:
    """The extent of one geom in the current state (see the module docstring).

    Args:
        model: The compiled model.
        data: The current state, after `mj_kinematics`, `mj_forward` or `mj_step`.
        geom: The geom id.
    """
    kind = int(model.geom_type[geom])
    size = np.asarray(model.geom_size[geom], dtype=np.float64)
    centre = np.asarray(data.geom_xpos[geom], dtype=np.float64)
    rot = _axes(data, geom)
    if kind == _G.mjGEOM_SPHERE:
        return Extent(centre[None, :].copy(), float(size[0]), exact=True)
    if kind == _G.mjGEOM_CAPSULE:
        half = rot[:, 2] * size[1]
        return Extent(np.stack([centre - half, centre + half]), float(size[0]), exact=True)
    if kind == _G.mjGEOM_CYLINDER:
        rim = _RIM * size[0]
        local = np.concatenate(
            [np.column_stack([rim, np.full(_RIM_SIDES, end * size[1])]) for end in (-1.0, 1.0)]
        )
        exact = False
    elif kind == _G.mjGEOM_BOX:
        local, exact = _CORNERS * size, True
    elif kind == _G.mjGEOM_ELLIPSOID:
        local, exact = _CORNERS * size, False
    else:
        aabb = np.asarray(model.geom_aabb[geom], dtype=np.float64)
        local, exact = aabb[:3] + _CORNERS * aabb[3:], False
    return Extent(local @ rot.T + centre, 0.0, exact)


def geom_z_range(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> tuple[float, float]:
    """The lowest and highest world height of one geom, metres (exact for primitive geoms).

    Args:
        model: The compiled model.
        data: The current state, after `mj_kinematics`, `mj_forward` or `mj_step`.
        geom: The geom id.
    """
    kind = int(model.geom_type[geom])
    size = np.asarray(model.geom_size[geom], dtype=np.float64)
    centre = np.asarray(data.geom_xpos[geom], dtype=np.float64)
    up = _axes(data, geom)[2]  # the z component of each geom axis
    if kind == _G.mjGEOM_SPHERE:
        reach = float(size[0])
    elif kind == _G.mjGEOM_CAPSULE:
        reach = float(size[1] * abs(up[2]) + size[0])
    elif kind == _G.mjGEOM_CYLINDER:
        reach = float(size[1] * abs(up[2]) + size[0] * math.sqrt(max(0.0, 1.0 - up[2] ** 2)))
    elif kind == _G.mjGEOM_ELLIPSOID:
        reach = float(np.linalg.norm(size * up))
    elif kind == _G.mjGEOM_BOX:
        reach = float(np.abs(size * up).sum())
    else:
        aabb = np.asarray(model.geom_aabb[geom], dtype=np.float64)
        centre = centre + _axes(data, geom) @ aabb[:3]
        reach = float(np.abs(aabb[3:] * up).sum())
    return float(centre[2]) - reach, float(centre[2]) + reach


def object_extents(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> tuple[Extent, ...]:
    """The extents of every geom of the object (see the module docstring).

    Args:
        model: The compiled model.
        data: The current state.
        obj: Name of the object's body.

    Raises:
        ValueError: If `obj` is not a body, or the body has no geoms.
    """
    return tuple(geom_extent(model, data, int(g)) for g in object_geoms(model, obj))


def lowest_point_z(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> float:
    """Height of the object's lowest point in the world frame, metres (exact for primitive geoms).

    Args:
        model: The compiled model.
        data: The current state.
        obj: Name of the object's body.

    Raises:
        ValueError: If `obj` is not a body, or the body has no geoms.
    """
    return min(geom_z_range(model, data, int(g))[0] for g in object_geoms(model, obj))


def surface_top_z(model: mujoco.MjModel, data: mujoco.MjData, surface: GeomQuery) -> float:
    """Height of the highest point of a surface's collision geoms, e.g. a shelf or the table, metres.

    Args:
        model: The compiled model.
        data: The current state.
        surface: The surface's geoms (`geom("table")`, a body name, ...).

    Raises:
        ValueError: If the surface names nothing in the model, or nothing that can collide.
    """
    return max(geom_z_range(model, data, int(g))[1] for g in resolve(model, surface).ids)


def table_top_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Height of the table's top surface in the world frame (0.0 for scenes built by `benchtop_sim`).

    Args:
        model: The compiled model.
        data: The current state.

    Raises:
        ValueError: If the model has no table geom.
    """
    index = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM))
    if index < 0:
        raise ValueError(f"This model has no table geom named {TABLE_GEOM!r}; build it from a SceneSpec.")
    return geom_z_range(model, data, index)[1]
