# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Pieces several tasks share: the 3 cm cube, yaw quaternions, arm readings and contact-force bookkeeping."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.contacts import ROBOT, TABLE, normal_force
from benchtop_sim.scene import ObjectSpec
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.units import ctrl_to_lerobot

if TYPE_CHECKING:
    import mujoco
    import numpy.typing as npt

    from benchtop_sim.regions import Sector

CUBE_HALF_EDGE: Final[float] = 0.015
"""Half the edge of the tasks' cubes (3 cm cubes, the size the SO-101 gripper was tested with in spike A)."""

CUBE_MASS_KG: Final[float] = 0.02
"""Mass of the tasks' cubes: 20 g, about a 3 cm wooden block."""

OFF_TABLE_Z: Final[float] = -0.02
"""An object whose centre is this far below the table top has fallen off the table, metres."""


def cube_spec(name: str, rgba: tuple[float, float, float, float]) -> ObjectSpec:
    """A movable 3 cm cube resting on the table top at the origin; tasks move it each episode."""
    return ObjectSpec(name, "box", (CUBE_HALF_EDGE,) * 3, pos=(0.0, 0.0, CUBE_HALF_EDGE), rgba=rgba)


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """The unit quaternion `(w, x, y, z)` of a rotation by `yaw` radians about the world `z` axis."""
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def flat_point(sector: Sector, z: float) -> Sector:
    """Validate that a sector is flat (objects rest on the table): its height band is the single value `z`.

    Returns:
        The sector unchanged.

    Raises:
        ValueError: If the height band is not exactly `(z, z)`.
    """
    if sector.height != (z, z):
        raise ValueError(
            f"A tabletop workspace must be flat at the object's centre height {z!r} m, got height "
            f"{sector.height!r}; use `Sector(..., height=({z}, {z}))`."
        )
    return sector


def arm_degrees(data: mujoco.MjData) -> npt.NDArray[np.float64]:
    """The five arm joints in LeRobot units (degrees), without the gripper, for jerk metrics."""
    return ctrl_to_lerobot(data.qpos[:NUM_JOINTS])[: NUM_JOINTS - 1]


def arm_contact_force(model: mujoco.MjModel, data: mujoco.MjData, objects: tuple[str, ...]) -> float:
    """Total normal contact force between the arm and the table plus the task's objects, newtons.

    Contacts of the arm with itself are not counted: they are part of the robot, not the task.
    """
    force = normal_force(model, data, ROBOT, TABLE)
    for obj in objects:
        force += normal_force(model, data, ROBOT, obj)
    return force


def horizontal_distance(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Distance between two points in the table plane (`x`, `y`), metres."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    return math.hypot(float(pa[0] - pb[0]), float(pa[1] - pb[1]))
