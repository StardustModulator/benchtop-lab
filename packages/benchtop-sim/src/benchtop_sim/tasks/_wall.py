# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The wall of `obstacle_place`: its model and its frame for route detection (`benchtop_sim.route`).

The wall is a 12 cm long, 1 cm thick, 5 cm tall block standing on the table. Like the box of `pick_place`
it is a mocap fixture: each episode places it and physics never moves it, so a policy cannot push it out of
the way. Its body's `x` axis is across the wall (`u`, toward the far side) and its `y` axis along it (`v`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from benchtop_sim.route import WallFrame
from benchtop_sim.scene import ObjectSpec

if TYPE_CHECKING:
    import mujoco

WALL_HALF_EXTENTS: Final[tuple[float, float, float]] = (0.005, 0.06, 0.025)
"""Half the wall's thickness (`u`), length (`v`) and height, metres."""

WALL: Final[ObjectSpec] = ObjectSpec(
    "wall",
    "box",
    WALL_HALF_EXTENTS,
    pos=(0.21, 0.0, WALL_HALF_EXTENTS[2]),
    rgba=(0.32, 0.35, 0.39, 1.0),  # dark slate, as the box of pick_place: a fixture, not something to move
    movable=False,
    mocap=True,
)
"""The wall: a block standing across the way from the cube to the goal, placed by the task each episode."""


def wall_frame(data: mujoco.MjData) -> WallFrame:
    """The wall's frame (`benchtop_sim.route.WallFrame`) in the current state."""
    body = data.body(WALL.name)
    rotation = body.xmat
    return WallFrame(
        centre=(float(body.xpos[0]), float(body.xpos[1])),
        yaw=math.atan2(float(rotation[3]), float(rotation[0])),
        half_length=WALL_HALF_EXTENTS[1],
    )
