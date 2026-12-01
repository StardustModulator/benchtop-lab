# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`obstacle_place`: carry a cube around a wall to the goal circle on its far side (PLAN §6.2, P5).

**Scene.** A 3 cm, 20 g red cube, a wall (12 cm long, 1 cm thick, 5 cm tall) and the green goal circle
(radius 4.5 cm, as in `push`). Each episode puts the wall's centre at a random spot of the workspace region,
standing across the line from the arm's base, turned by up to 10° more; the cube 6 cm (± 4 mm) in front
of the wall's centre line, on the arm's side, and the goal circle 6 cm (± 5 mm) behind it, each up to
1 cm to either side of the wall's middle and the cube at any yaw. The straight line from the cube to the goal
runs through the wall, and going around either end is about as long: both routes are equally valid. Physics
never moves the wall.

**Success.** The cube went around the wall (route `left` or `right`, below), and the whole cube is inside
the goal circle's cylinder, from 1 mm below the table to 3.5 cm above it (so on the table, not held over it),
it has been still for 10 consecutive control steps (speed and displacement per step below 1 cm/s) and no
part of the arm touches it. A cube lifted over the wall, or pushed through it, and placed in the goal does
not count: the task has exactly two routes, around one end of the wall or the other.

**Route** (`benchtop_sim.route`). Which way the cube went around the wall: `left` (around the end on the
arm's left, the counter-clockwise end), `right`, or `none`: still on the arm's side, or got to the far side
over or through the wall. It is read from the cube's centre every step and decided where the cube last
crossed the wall's centre line toward the far side; a crossing counts as going around an end only more than
`ROUTE_MARGIN_M` (2.1 cm, the cube's half-diagonal) beyond it, since a 3 cm cube crossing closer may have
overlapped the wall, at table height or held over its end. The
metric `route` reports it as `+1` (`left`), `−1` (`right`) or `0` (`none`), a category:
`benchtop_sim.route.route_name` turns the code back into a name.

**Stages.** `reach` once the gripper tip (the `gripperframe` site, between the fingertips) comes within
`reach_radius_m` (3 cm) of the cube's centre or a jaw touches the cube; `grasp` once the cube is grasped
(both jaws pinch it and it is off the table); `route` once the cube has gone around an end of the wall to
the far side (route `left` or `right`); `place` on success. Each stage counts only after the ones before it.

**Collisions and drops.** Every control step that ends with the arm or the cube touching the wall adds one
to `collisions_with_obstacle` and reports the failure flag `collision` (contact is read once per control
step, so a bump that begins and ends within one step's physics substeps is not counted). A drop is the jaws
letting go of the grasped cube in the air with its centre outside the goal circle; it adds one to `drops`
and reports `dropped` for that step. Setting the cube down first is not a drop, and neither is letting go
while the cube touches anything but the arm, the wall included (that contact already counts as a collision).

**Metrics** (after every step; the final step's values describe the episode): `route`,
`collisions_with_obstacle`, `final_object_error_m` (the cube's centre to the goal's centre in the table plane
now, metres), `min_object_error_m` (the closest it has been), `drops`, `max_contact_force` (the largest total
contact force between the arm and the table, the cube or the wall so far, newtons), `path_length_m` and
`joint_jerk`. A cube that falls off the table reports the failure flag `off_table`.
"""

from __future__ import annotations

import math
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco

from benchtop_sim.contacts import ROBOT, resolve, touching
from benchtop_sim.grasp import grasp_check
from benchtop_sim.kinematics import TCP_SITE
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.placement import CylinderRegion, RestingTracker, in_region
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.route import ROUTE_CODES, RouteTracker, WallFrame
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.stages import StageMachine
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks._box import DropCounter, supported
from benchtop_sim.tasks._shared import (
    CUBE_HALF_EDGE,
    OFF_TABLE_Z,
    arm_contact_force,
    arm_degrees,
    flat_point,
    horizontal_distance,
    yaw_quat,
)
from benchtop_sim.tasks._wall import WALL, WALL_HALF_EXTENTS, wall_frame
from benchtop_sim.tasks.pick_lift import PICK_CUBE
from benchtop_sim.tasks.push import GOAL, GOAL_HALF_THICKNESS, REGION_FLOOR_M

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from benchtop_sim.regions import Region
    from benchtop_sim.route import Route

__all__ = ["OBSTACLE_CUBE", "OBSTACLE_WORKSPACE", "ROUTE_MARGIN_M", "ObstaclePlaceTask"]

OBSTACLE_CUBE: Final[ObjectSpec] = PICK_CUBE
"""The cube to move: 3 cm, Okabe-Ito vermillion ("the red cube"), as in `pick_lift`."""

WALL_CENTRE_HEIGHT: Final[float] = WALL_HALF_EXTENTS[2]

OBSTACLE_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(
        radius=(0.21, 0.23), yaw_deg=(-25.0, 25.0), height=(WALL_CENTRE_HEIGHT, WALL_CENTRE_HEIGHT)
    ),
    outer=Sector(radius=(0.20, 0.24), yaw_deg=(-35.0, 35.0), height=(WALL_CENTRE_HEIGHT, WALL_CENTRE_HEIGHT)),
)
"""Where the wall's centre goes; the cube and the goal are placed around it."""

CUBE_OFFSET_M: Final[tuple[float, float]] = (0.06, 0.004)
"""The cube's distance in front of the wall's centre line, and how much it varies either way, metres."""

GOAL_OFFSET_M: Final[tuple[float, float]] = (0.06, 0.005)
"""The goal's distance behind the wall's centre line, and how much it varies either way, metres."""

SIDEWAYS_M: Final[float] = 0.01
"""The cube and the goal are each up to this far to either side of the wall's middle, metres."""

ROUTE_MARGIN_M: Final[float] = math.sqrt(2.0) * CUBE_HALF_EDGE
"""A crossing of the wall's line counts as going around an end only this far beyond it, metres: the cube's
half-diagonal (about 2.1 cm), the farthest any part of it reaches from its centre in the table plane at any
yaw, so a cube whose centre crosses farther out cannot have overlapped the wall."""

WALL_TURN_DEG: Final[float] = 10.0
"""The wall is turned up to this far either way from standing square to the arm, degrees."""

_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Put the red cube in the green circle behind the wall.",
    "Carry the red cube around the wall to the green circle.",
    "Move the red cube to the green circle on the other side of the wall.",
)


class ObstaclePlaceTask(Task):
    """Carry the cube around the wall to the goal circle (see the module docstring).

    Args:
        max_height_m: Top of the goal region above the table, metres: a cube higher is not in it.
        reach_radius_m: The tip within this distance of the cube's centre reaches the `reach` stage.
        workspace: Where the wall's centre may go. Both sectors must be flat at the wall's centre height.

    Attributes:
        goal_region: The goal region, in the goal marker's frame so it follows the marker each episode.
        frame: The wall's frame this episode (after `begin_episode`), or `None`.
        cube_start: Where the cube's centre starts this episode (after `begin_episode`), or `None`.
        goal_pos: Where the goal's centre is this episode (after `begin_episode`), or `None`.

    Examples:
        >>> ObstaclePlaceTask().stages
        ('reach', 'grasp', 'route', 'place')
    """

    name: ClassVar[str] = "obstacle_place"
    stages: ClassVar[tuple[str, ...]] = ("reach", "grasp", "route", "place")
    episode_length: ClassVar[int] = 450
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "route": "Way around the wall, a category: +1 left, −1 right, 0 none (over, through or not yet).",
            "collisions_with_obstacle": "Control steps ending with the arm or the cube touching the wall.",
            "final_object_error_m": "Cube centre to goal centre in the table plane now, metres.",
            "min_object_error_m": "Closest the cube's centre has come to the goal's centre, metres.",
            "drops": "Times the jaws let go of the grasped cube in the air, outside the goal circle.",
            "max_contact_force": "Largest total force of the arm on the table, cube and wall, newtons.",
            "path_length_m": "Distance the gripper tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        max_height_m: float = 0.035,
        reach_radius_m: float = 0.03,
        workspace: Workspace = OBSTACLE_WORKSPACE,
    ) -> None:
        if not (math.isfinite(reach_radius_m) and reach_radius_m > 0):
            raise ValueError(
                f"ObstaclePlaceTask: `reach_radius_m` must be a positive number, got {reach_radius_m!r}."
            )
        if not (math.isfinite(max_height_m) and max_height_m > 2.0 * CUBE_HALF_EDGE):
            raise ValueError(
                f"ObstaclePlaceTask: `max_height_m` must exceed the cube edge ({2.0 * CUBE_HALF_EDGE} m), "
                f"or a cube on the table is never in the goal; got {max_height_m!r}."
            )
        flat_point(workspace.in_distribution, WALL_CENTRE_HEIGHT)
        flat_point(workspace.outer, WALL_CENTRE_HEIGHT)
        self.max_height_m = float(max_height_m)
        self.reach_radius_m = float(reach_radius_m)
        self.workspace = workspace
        bottom = REGION_FLOOR_M - GOAL_HALF_THICKNESS  # in the goal body's frame, whose origin is 0.5 mm up
        top = self.max_height_m - GOAL_HALF_THICKNESS
        self.goal_region = CylinderRegion(
            center=(0.0, 0.0, (bottom + top) / 2.0),
            radius=GOAL.size[0],
            half_height=(top - bottom) / 2.0,
            frame=GOAL.name,
        )
        self.frame: WallFrame | None = None
        self.cube_start: tuple[float, float, float] | None = None
        self.goal_pos: tuple[float, float, float] | None = None
        self._tip_site = -1
        self._resting = RestingTracker(OBSTACLE_CUBE.name)
        self._route = RouteTracker(WALL_HALF_EXTENTS[1], ROUTE_MARGIN_M)
        self._drops = DropCounter()
        self._stages = StageMachine(self.stages)
        self._motion = MotionTracker()
        self._collisions = 0
        self._error = math.inf
        self._min_error = math.inf
        self._max_force = 0.0

    @property
    def route(self) -> Route:
        """The cube's route around the wall so far this episode (`left`, `right` or `none`)."""
        return self._route.route

    def scene_spec(self) -> SceneSpec:
        """The default table with the cube, the wall and the goal circle."""
        return SceneSpec(objects=(OBSTACLE_CUBE, WALL, GOAL))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """The wall's centre in `region`, turned up to 10°; the cube in front of it and the goal behind it."""
        centre = self.workspace.sample(region, rng)
        yaw = math.atan2(float(centre[1]), float(centre[0])) + math.radians(
            float(rng.uniform(-WALL_TURN_DEG, WALL_TURN_DEG))
        )
        frame = WallFrame(
            centre=(float(centre[0]), float(centre[1])), yaw=yaw, half_length=WALL_HALF_EXTENTS[1]
        )
        (cube_u, cube_du), (goal_u, goal_du) = CUBE_OFFSET_M, GOAL_OFFSET_M
        cube = frame.to_world(
            -cube_u + float(rng.uniform(-cube_du, cube_du)),
            float(rng.uniform(-SIDEWAYS_M, SIDEWAYS_M)),
            CUBE_HALF_EDGE,
        )
        goal = frame.to_world(
            goal_u + float(rng.uniform(-goal_du, goal_du)),
            float(rng.uniform(-SIDEWAYS_M, SIDEWAYS_M)),
            GOAL_HALF_THICKNESS,
        )
        cube_yaw = float(rng.uniform(-math.pi, math.pi))
        return InitState(
            objects={
                OBSTACLE_CUBE.name: ObjectPose(
                    (float(cube[0]), float(cube[1]), CUBE_HALF_EDGE), yaw_quat(cube_yaw)
                ),
                WALL.name: ObjectPose((frame.centre[0], frame.centre[1], WALL_CENTRE_HEIGHT), yaw_quat(yaw)),
                GOAL.name: ObjectPose((float(goal[0]), float(goal[1]), GOAL_HALF_THICKNESS)),
            }
        )

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record the wall's frame, the cube and the goal; clear the windows, route, counts and metrics."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        self.frame = wall_frame(data)
        cube, goal = data.body(OBSTACLE_CUBE.name).xpos, data.body(GOAL.name).xpos
        self.cube_start = (float(cube[0]), float(cube[1]), float(cube[2]))
        self.goal_pos = (float(goal[0]), float(goal[1]), float(goal[2]))
        self._resting.reset(model, data)
        self._route.reset(self.frame.to_local(cube)[0])
        self._drops.reset()
        self._stages.reset()
        self._motion.reset(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))
        self._collisions = 0
        self._error = horizontal_distance(cube, goal)
        self._min_error = self._error
        self._max_force = 0.0

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check grasp, route, the goal region, the resting window and contact; count collisions and drops."""
        if self.frame is None or self.goal_pos is None:
            raise RuntimeError(
                "ObstaclePlaceTask.evaluate(): call begin_episode() first (reset the environment)."
            )
        cube, goal = data.body(OBSTACLE_CUBE.name).xpos, data.body(GOAL.name).xpos
        tip = data.site_xpos[self._tip_site]
        grasp = grasp_check(model, data, OBSTACLE_CUBE.name)
        route = self._route.update(self.frame.to_local(cube)[0])
        in_goal = in_region(model, data, OBSTACLE_CUBE.name, self.goal_region, whole=True)
        resting = self._resting.update(model, data)
        around = route != "none"
        success = around and in_goal and resting and not touching(model, data, OBSTACLE_CUBE.name, ROBOT)
        self._error = horizontal_distance(cube, goal)
        flags: set[str] = set()
        if touching(model, data, WALL.name, resolve(model, ROBOT, OBSTACLE_CUBE.name)):
            self._collisions += 1
            flags.add("collision")
        if self._drops.update(
            grasp,
            over_inside=self._error <= GOAL.size[0],
            supported=partial(supported, model, data, OBSTACLE_CUBE.name),
        ):
            flags.add("dropped")
        if float(cube[2]) < OFF_TABLE_Z:
            flags.add("off_table")
        self._min_error = min(self._min_error, self._error)
        self._max_force = max(
            self._max_force, arm_contact_force(model, data, (OBSTACLE_CUBE.name, WALL.name))
        )
        self._motion.update(tip, arm_degrees(data), float(data.time))
        reached = math.dist(tip, cube) <= self.reach_radius_m or grasp.fixed_jaw or grasp.moving_jaw
        stage = self._stages.update(
            {"reach": reached, "grasp": grasp.grasped, "route": around, "place": success}
        )
        return TaskStatus(success=success, stage=stage, failure_flags=frozenset(flags))

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """The metrics of the module docstring."""
        return {
            "route": ROUTE_CODES[self._route.route],
            "collisions_with_obstacle": float(self._collisions),
            "final_object_error_m": self._error,
            "min_object_error_m": self._min_error,
            "drops": float(self._drops.drops),
            "max_contact_force": self._max_force,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }
