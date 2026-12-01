# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The open-top box of `pick_place` and `sort`: its model, what counts as inside it, layouts and drops.

**The box.** An 8 cm square tray, 3 cm tall, with 4 mm walls and floor (`BOX`, a `"bin"` object). It is a
mocap fixture: each episode places it, and physics never moves it, so a policy cannot drag the box over a
cube. Its frame's origin is the centre of its outside, 1.5 cm above the table.

**Placed in the box** (`box_region`, the success check): the *whole* cube lies inside the box's inner
walls, from 1 mm below the top of its floor up to `max_height_m` (4 cm) above it. That is taller than the
walls (2.6 cm inside) because a 3 cm cube standing on the floor sticks out over the rim; it is short
enough that a cube held above the box, or stacked on another cube in the box, is not in it.

**In the box** (`box_contents`, for the cubes that must stay out): a cube is in the box when its centre is
over the inside of the box and either its lowest point is below the rim (`entered_box`) or it touches
another cube that is in the box. This is deliberately looser than "placed": a cube tilted against a wall,
or stacked on a cube in the box (whose top is above the 2.6 cm rim), is in the box; a cube carried over the
box above the rim, touching nothing there, is not. (Touching the box itself needs no rule of its own: every
part of the box is at or below the rim.)

**Drops** (`DropCounter`): the jaws letting go of a grasped cube in the air, unless its centre is over the
inside of the box (that is how a cube is put in the box). Setting it down first, on the table, the box's rim
or another cube (anything but the arm touches it when the jaws let go), is not a drop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.contacts import ROBOT, contacts_with, resolve, touching
from benchtop_sim.extent import lowest_point_z
from benchtop_sim.placement import BoxRegion, object_position
from benchtop_sim.scene import ObjectSpec
from benchtop_sim.tasks._shared import CUBE_HALF_EDGE, horizontal_distance

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import mujoco
    import numpy.typing as npt

    from benchtop_sim.grasp import GraspCheck
    from benchtop_sim.regions import Region, Workspace

    FloatArray = npt.NDArray[np.float64]

BOX_HALF_EXTENTS: Final[tuple[float, float, float]] = (0.04, 0.04, 0.015)
"""Half-lengths of the outside of the box, metres: 8 cm square, 3 cm tall."""

BOX_WALL: Final[float] = 0.004
"""Thickness of the box's walls and floor, metres."""

BOX_INNER_HALF: Final[float] = BOX_HALF_EXTENTS[0] - BOX_WALL
"""Half the inside width of the box, metres (7.2 cm inside)."""

BOX_FLOOR_TOP: Final[float] = BOX_WALL - BOX_HALF_EXTENTS[2]
"""Height of the top of the box's floor in the box's frame, metres (its origin is 1.5 cm above the table)."""

BOX_RIM: Final[float] = BOX_HALF_EXTENTS[2]
"""Height of the top of the box's walls in the box's frame, metres."""

BOX: Final[ObjectSpec] = ObjectSpec(
    "box",
    "bin",
    (*BOX_HALF_EXTENTS, BOX_WALL),
    pos=(0.22, 0.0, BOX_HALF_EXTENTS[2]),
    rgba=(0.32, 0.35, 0.39, 1.0),  # dark slate: neutral, so no cube's colour word could name it
    movable=False,
    mocap=True,
)
"""The box: an open-top tray placed by the task each episode."""

BOX_HALF_DIAGONAL: Final[float] = math.hypot(BOX_HALF_EXTENTS[0], BOX_HALF_EXTENTS[1])
CUBE_HALF_DIAGONAL: Final[float] = math.sqrt(2.0) * CUBE_HALF_EDGE
REGION_FLOOR_SLACK_M: Final[float] = 0.001
"""The placement region starts 1 mm below the box's floor (a resting cube sinks a fraction of a mm)."""

_MAX_LAYOUTS: Final[int] = 2_000
_MAX_TRIES: Final[int] = 200


def box_region(max_height_m: float) -> BoxRegion:
    """The placement region: inside the walls, from 1 mm below the floor's top to `max_height_m` above it.

    Raises:
        ValueError: If `max_height_m` does not leave room for a cube standing on the floor.

    Examples:
        >>> [round(v, 4) for v in box_region(0.04).half_size]
        [0.036, 0.036, 0.0205]
    """
    if not (math.isfinite(max_height_m) and max_height_m > 2.0 * CUBE_HALF_EDGE):
        raise ValueError(
            f"`max_height_m` must exceed the cube's edge ({2.0 * CUBE_HALF_EDGE} m), or a cube standing on "
            f"the box's floor is never inside the box; got {max_height_m!r}."
        )
    bottom = BOX_FLOOR_TOP - REGION_FLOOR_SLACK_M
    top = BOX_FLOOR_TOP + max_height_m
    return BoxRegion(
        center=(0.0, 0.0, (bottom + top) / 2.0),
        half_size=(BOX_INNER_HALF, BOX_INNER_HALF, (top - bottom) / 2.0),
        frame=BOX.name,
    )


def over_box(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> bool:
    """Whether the object's centre is over the inside of the box, at any height."""
    return bool(_over_inside(data, np.asarray([object_position(model, data, obj)]))[0])


def entered_box(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> bool:
    """Whether the object has entered the box: centre over its inside and lowest point below its rim."""
    rim = float(data.body(BOX.name).xpos[2]) + BOX_RIM
    return over_box(model, data, obj) and lowest_point_z(model, data, obj) < rim


def box_contents(model: mujoco.MjModel, data: mujoco.MjData, objects: Sequence[str]) -> frozenset[str]:
    """Which of `objects` are in the box (see the module docstring), including ones stacked on each other."""
    centres = np.asarray([object_position(model, data, obj) for obj in objects])
    over = [obj for obj, inside in zip(objects, _over_inside(data, centres), strict=True) if inside]
    if not over:
        return frozenset()
    rim = float(data.body(BOX.name).xpos[2]) + BOX_RIM
    inside = {obj for obj in over if lowest_point_z(model, data, obj) < rim}
    changed = True
    while changed:
        changed = False
        for obj in over:
            if obj not in inside and any(touching(model, data, obj, other) for other in inside):
                inside.add(obj)
                changed = True
    return frozenset(inside)


def supported(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> bool:
    """Whether anything but the arm touches the object (the table, the box, another object)."""
    others, _ = contacts_with(model, data, obj)
    return bool((~resolve(model, ROBOT).mask[others]).any())


def _over_inside(data: mujoco.MjData, points: FloatArray) -> npt.NDArray[np.bool_]:
    box = data.body(BOX.name)
    local = (points - box.xpos) @ box.xmat.reshape(3, 3)
    return np.asarray(np.all(np.abs(local[:, :2]) <= BOX_INNER_HALF, axis=1))


@dataclass(frozen=True, slots=True)
class Layout:
    """Where the box and the cubes start (table-plane centres and yaws, radians).

    Attributes:
        box: Centre of the box `(x, y)`.
        box_yaw: Yaw of the box, in `[-pi/4, pi/4)` (the square box looks the same every quarter turn).
        cubes: Centre `(x, y)` and yaw of each cube, in the order asked for.
    """

    box: tuple[float, float]
    box_yaw: float
    cubes: tuple[tuple[float, float, float], ...]


def sample_layout(
    workspace: Workspace,
    region: Region,
    rng: np.random.Generator,
    *,
    cubes: int,
    box_gap_m: float,
    cube_gap_m: float,
    key_cube: int = 0,
) -> Layout:
    """Draw the box and `cubes` cubes so nothing overlaps and the open jaws fit between them.

    The box centre and the cube centres are uniform by area, conditioned on gaps: every cube's centre is at
    least `box_gap_m` plus both half-diagonals from the box centre, and at least `cube_gap_m` plus two cube
    half-diagonals from every other cube; those bounds hold at any yaw. The box and the *key* cube (the one
    the task is about) come from `region`. The other cubes come from `region` too when it is
    `in_distribution`, and from anywhere in the workspace's outer sector when it is `extrapolation`: an
    extrapolation episode moves what the task is about out of the training region, and five objects would
    not fit in the thin ring anyway. The cubes are drawn in order, except that in `extrapolation` the key cube
    is drawn first; an `in_distribution` layout therefore does not depend on `key_cube`.

    Raises:
        ValueError: If `key_cube` is not the index of one of the cubes.
        RuntimeError: If no layout fits (a region too small for that many objects and gaps).
    """
    if not 0 <= key_cube < cubes:
        raise ValueError(f"sample_layout: `key_cube` must be in [0, {cubes}), got {key_cube!r}.")
    to_box = BOX_HALF_DIAGONAL + CUBE_HALF_DIAGONAL + box_gap_m
    to_cube = 2.0 * CUBE_HALF_DIAGONAL + cube_gap_m
    order = list(range(cubes))
    if region != "in_distribution":
        order = [key_cube, *(index for index in order if index != key_cube)]
    for _ in range(_MAX_LAYOUTS):
        box = workspace.sample(region, rng)
        placed: dict[int, FloatArray] = {}
        for index in order:
            for _ in range(_MAX_TRIES):
                if index == key_cube or region == "in_distribution":
                    cube = workspace.sample(region, rng)
                else:
                    cube = workspace.outer.sample(rng)
                if horizontal_distance(cube, box) >= to_box and all(
                    horizontal_distance(cube, other) >= to_cube for other in placed.values()
                ):
                    placed[index] = cube
                    break
            else:
                break
        if len(placed) == cubes:
            box_yaw = float(rng.uniform(-math.pi / 4.0, math.pi / 4.0))
            yaws = rng.uniform(-math.pi, math.pi, size=cubes)
            return Layout(
                box=(float(box[0]), float(box[1])),
                box_yaw=box_yaw,
                cubes=tuple((float(placed[i][0]), float(placed[i][1]), float(yaws[i])) for i in range(cubes)),
            )
    raise RuntimeError(
        f"Found no layout of the box and {cubes} cube(s) in the {region!r} region after {_MAX_LAYOUTS} "
        "tries; the region is too small for the objects and gaps. Check the task's `workspace` and gaps."
    )


class DropCounter:
    """Counts drops of one cube (see the module docstring); call `reset` at the start of each episode.

    Examples:
        >>> counter = DropCounter()
        >>> counter.drops
        0
    """

    def __init__(self) -> None:
        self._holding = False
        self.drops = 0

    def reset(self) -> None:
        """Forget the grasp and the count."""
        self._holding = False
        self.drops = 0

    def update(self, grasp: GraspCheck, *, over_inside: bool, supported: Callable[[], bool]) -> bool:
        """Record one step's grasp check; returns whether the cube was dropped in this step.

        Args:
            grasp: This step's grasp check of the cube.
            over_inside: Whether the cube's centre is over the inside of the box (`over_box`).
            supported: Says whether anything but the arm touches the cube (e.g. a `functools.partial` of
                `supported`); called only on the step the jaws let go, so most steps skip the contact scan.
        """
        if grasp.grasped:
            self._holding = True
            return False
        if not self._holding or grasp.fixed_jaw or grasp.moving_jaw:
            return False
        self._holding = False
        if grasp.on_table or grasp.clearance_m <= 0.0 or over_inside or supported():
            return False
        self.drops += 1
        return True
