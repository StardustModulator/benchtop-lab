# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`push`: push a cube across the table into a goal circle and leave it there at rest (PLAN §6.2).

**Scene.** One 3 cm, 20 g cube and a flat goal circle (radius `goal_radius_m`, 4.5 cm) drawn on the table.
Nothing collides with the circle, so the cube slides over it. Each episode puts the cube at a random spot of
the workspace region, at a random yaw, and the goal centre at another random spot of the same region,
`min_goal_distance_m` to `max_goal_distance_m` (7 to 12 cm) away from the cube. The cube therefore always
starts wholly outside the circle.

**Success.** The whole cube is inside the goal region (the circle, from 1 mm below the table top up to
`max_height_m`, 3.5 cm), it has been still for 10 consecutive control steps (both its speed and its
displacement per step below 1 cm/s), and no part of the arm touches it. A cube still being pressed by the
gripper, or held above the circle, does not count; the arm must let go. The check looks at the outcome, not
at how the cube got there: carrying it into the circle and setting it down also succeeds.

**Stages.** `contact` once any part of the arm touches the cube; `push` once the whole cube is inside the
goal region; `settle` on success. Each stage counts only after the ones before it.

**Metrics** (after every step; the final step's values describe the episode): `final_object_error_m` (the
cube's centre to the goal centre in the table plane now, metres), `min_object_error_m` (the closest it has
been), `object_travel_m` (how far the cube's centre is from where it started, metres),
`max_contact_force` (the largest total contact force between the arm and the table or the cube so far,
newtons), `path_length_m` and `joint_jerk`. A cube pushed off the table reports the failure flag
`off_table`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco

from benchtop_sim.builder import mocap_id
from benchtop_sim.contacts import ROBOT, touching
from benchtop_sim.kinematics import TCP_SITE
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.placement import CylinderRegion, RestingTracker, in_region
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.stages import StageMachine
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks._shared import (
    CUBE_HALF_EDGE,
    OFF_TABLE_Z,
    arm_contact_force,
    arm_degrees,
    cube_spec,
    flat_point,
    horizontal_distance,
    yaw_quat,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from benchtop_sim.regions import Region

__all__ = ["GOAL", "PUSH_CUBE", "PUSH_WORKSPACE", "PushCheck", "PushTask", "push_check"]

PUSH_CUBE: Final = cube_spec("cube", (0.0, 0.447, 0.698, 1.0))  # Okabe-Ito blue
"""The cube to push: 3 cm, Okabe-Ito blue."""

GOAL_HALF_THICKNESS: Final[float] = 0.0005
"""Half the thickness of the goal circle drawn on the table, metres (it is 1 mm thick)."""

GOAL: Final[ObjectSpec] = ObjectSpec(
    "goal",
    "cylinder",
    (0.045, GOAL_HALF_THICKNESS),
    pos=(0.30, 0.0, GOAL_HALF_THICKNESS),
    rgba=(0.0, 0.620, 0.451, 1.0),  # Okabe-Ito bluish green, "the green circle"
    movable=False,
    collide=False,
    mocap=True,
)
"""The goal circle, a marker nothing touches (radius 4.5 cm; `PushTask(goal_radius_m=...)` resizes it)."""

PUSH_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(
        radius=(0.19, 0.26), yaw_deg=(-35.0, 35.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)
    ),
    outer=Sector(radius=(0.165, 0.29), yaw_deg=(-50.0, 50.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)),
)
"""Where the cube and the goal centre go: a band in front of the arm, and a ring around it."""

REGION_FLOOR_M: Final[float] = -0.001
"""The goal region starts 1 mm below the table top (a resting cube sinks a fraction of a millimetre)."""

_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Push the blue cube into the green circle.",
    "Slide the blue cube onto the green circle and leave it there.",
    "Move the blue cube into the green circle by pushing it.",
)
_MAX_ATTEMPTS: Final[int] = 10_000
_CUBE_HALF_DIAGONAL: Final[float] = math.sqrt(2.0) * CUBE_HALF_EDGE


@dataclass(frozen=True, slots=True)
class PushCheck:
    """The outcome of the `push` success check for one state.

    Attributes:
        in_goal: Whether the whole cube is inside the goal region.
        resting: Whether the cube has been still for the whole resting window.
        released: Whether no part of the arm touches the cube.
        success: All three.
    """

    in_goal: bool
    resting: bool
    released: bool
    success: bool


def push_check(*, in_goal: bool, resting: bool, released: bool) -> PushCheck:
    """The `push` success condition: the whole cube in the goal region, at rest, and let go.

    Examples:
        >>> push_check(in_goal=True, resting=True, released=False).success
        False
        >>> push_check(in_goal=True, resting=True, released=True).success
        True
    """
    return PushCheck(in_goal, resting, released, success=in_goal and resting and released)


class PushTask(Task):
    """Push the cube into the goal circle and leave it there (see the module docstring).

    Args:
        goal_radius_m: Radius of the goal circle, metres.
        min_goal_distance_m: Smallest distance from the cube's start to the goal centre, metres. It must
            exceed the goal radius plus half the cube's diagonal (2.1 cm), so no episode starts with the
            cube touching the circle.
        max_goal_distance_m: Largest distance from the cube's start to the goal centre, metres.
        max_height_m: Top of the goal region above the table, metres: a cube held higher is not in it.
        workspace: Where the cube and the goal centre may go. Both sectors must be flat at the cube's
            centre height.

    Attributes:
        goal_region: The goal region, in the goal marker's frame so it moves with the marker each episode.
        cube_start: Where the cube's centre starts this episode (after `begin_episode`), or `None`.
        goal_pos: The goal centre on the table this episode (after `sample_init`), or `None`.

    Examples:
        >>> PushTask().stages
        ('contact', 'push', 'settle')
    """

    name: ClassVar[str] = "push"
    stages: ClassVar[tuple[str, ...]] = ("contact", "push", "settle")
    episode_length: ClassVar[int] = 300
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "final_object_error_m": "Cube centre to goal centre in the table plane now, metres.",
            "min_object_error_m": "Closest the cube's centre has come to the goal centre, metres.",
            "object_travel_m": "Distance from the cube's centre to where it started, now, metres.",
            "max_contact_force": "Largest total force of the arm on the table and cube so far, newtons.",
            "path_length_m": "Distance the gripper tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        goal_radius_m: float = 0.045,
        min_goal_distance_m: float = 0.07,
        max_goal_distance_m: float = 0.12,
        max_height_m: float = 0.035,
        workspace: Workspace = PUSH_WORKSPACE,
    ) -> None:
        values = (
            ("goal_radius_m", goal_radius_m),
            ("min_goal_distance_m", min_goal_distance_m),
            ("max_goal_distance_m", max_goal_distance_m),
            ("max_height_m", max_height_m),
        )
        for name, value in values:
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"PushTask: `{name}` must be a positive number, got {value!r}.")
        if goal_radius_m <= _CUBE_HALF_DIAGONAL:
            raise ValueError(
                "PushTask: `goal_radius_m` must exceed half the cube's diagonal "
                f"({_CUBE_HALF_DIAGONAL:.4f} m), or the cube never fits wholly inside the circle; "
                f"got {goal_radius_m!r}."
            )
        if min_goal_distance_m <= goal_radius_m + _CUBE_HALF_DIAGONAL:
            raise ValueError(
                "PushTask: `min_goal_distance_m` must exceed `goal_radius_m` plus half the cube's diagonal "
                f"({goal_radius_m + _CUBE_HALF_DIAGONAL:.4f} m), or an episode could start with the cube on "
                f"the circle; got {min_goal_distance_m!r}."
            )
        if max_goal_distance_m < min_goal_distance_m:
            raise ValueError(
                f"PushTask: `max_goal_distance_m` ({max_goal_distance_m!r}) must be at least "
                f"`min_goal_distance_m` ({min_goal_distance_m!r})."
            )
        if max_height_m <= 2 * CUBE_HALF_EDGE:
            raise ValueError(
                f"PushTask: `max_height_m` must exceed the cube's edge ({2 * CUBE_HALF_EDGE} m), or a cube "
                f"resting on the table never fits in the goal region; got {max_height_m!r}."
            )
        flat_point(workspace.in_distribution, CUBE_HALF_EDGE)
        flat_point(workspace.outer, CUBE_HALF_EDGE)
        self.goal_radius_m = float(goal_radius_m)
        self.min_goal_distance_m = float(min_goal_distance_m)
        self.max_goal_distance_m = float(max_goal_distance_m)
        self.max_height_m = float(max_height_m)
        self.workspace = workspace
        bottom = REGION_FLOOR_M - GOAL_HALF_THICKNESS  # in the goal body's frame, whose origin is 0.5 mm up
        top = self.max_height_m - GOAL_HALF_THICKNESS
        self.goal_region = CylinderRegion(
            center=(0.0, 0.0, (bottom + top) / 2.0),
            radius=self.goal_radius_m,
            half_height=(top - bottom) / 2.0,
            frame=GOAL.name,
        )
        self.cube_start: tuple[float, float, float] | None = None
        self.goal_pos: tuple[float, float, float] | None = None
        self._tip_site = -1
        self._cube_body = -1
        self._goal_mocap = -1
        self._resting = RestingTracker(PUSH_CUBE.name)
        self._stages = StageMachine(self.stages)
        self._motion = MotionTracker()
        self._last = PushCheck(in_goal=False, resting=False, released=True, success=False)
        self._error = math.inf
        self._min_error = math.inf
        self._travel = 0.0
        self._max_force = 0.0

    def scene_spec(self) -> SceneSpec:
        """The default table with the cube and the goal circle."""
        goal = GOAL if self.goal_radius_m == GOAL.size[0] else _resized_goal(self.goal_radius_m)
        return SceneSpec(objects=(PUSH_CUBE, goal))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """The cube at a uniform spot of `region` and a uniform yaw; the goal elsewhere in `region`.

        The goal centre is drawn uniformly from `region` until it lies between `min_goal_distance_m` and
        `max_goal_distance_m` from the cube.

        Raises:
            RuntimeError: If no goal fits (a region too small for the distances).
        """
        cube = self.workspace.sample(region, rng)
        yaw = float(rng.uniform(-math.pi, math.pi))
        for _ in range(_MAX_ATTEMPTS):
            goal = self.workspace.sample(region, rng)
            if self.min_goal_distance_m <= horizontal_distance(cube, goal) <= self.max_goal_distance_m:
                break
        else:
            raise RuntimeError(
                f"PushTask: found no goal {self.min_goal_distance_m}-{self.max_goal_distance_m} m from the "
                f"cube in the {region!r} region after {_MAX_ATTEMPTS} tries; the region is too small for "
                "those distances. Check `PushTask(workspace=..., min_goal_distance_m=...)`."
            )
        self.goal_pos = (float(goal[0]), float(goal[1]), GOAL_HALF_THICKNESS)
        return InitState(
            objects={
                PUSH_CUBE.name: ObjectPose((float(cube[0]), float(cube[1]), CUBE_HALF_EDGE), yaw_quat(yaw)),
                GOAL.name: ObjectPose(self.goal_pos),
            }
        )

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record where the cube and the goal are; clear the resting window, the stages and the metrics."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        self._cube_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PUSH_CUBE.name))
        self._goal_mocap = mocap_id(model, GOAL.name)
        start = data.xpos[self._cube_body]
        goal = data.mocap_pos[self._goal_mocap]
        self.cube_start = (float(start[0]), float(start[1]), float(start[2]))
        self.goal_pos = (float(goal[0]), float(goal[1]), float(goal[2]))
        self._resting.reset(model, data)
        self._stages.reset()
        self._motion.reset(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))
        self._last = PushCheck(in_goal=False, resting=False, released=True, success=False)
        self._error = horizontal_distance(start, goal)
        self._min_error = self._error
        self._travel = 0.0
        self._max_force = 0.0

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check the goal region, the resting window and contact after one step; update the metrics."""
        if self.cube_start is None:
            raise RuntimeError("PushTask.evaluate(): call begin_episode() first (reset the environment).")
        cube = data.xpos[self._cube_body]
        touched = touching(model, data, PUSH_CUBE.name, ROBOT)
        check = push_check(
            in_goal=in_region(model, data, PUSH_CUBE.name, self.goal_region, whole=True),
            resting=self._resting.update(model, data),
            released=not touched,
        )
        self._last = check
        self._error = horizontal_distance(cube, data.mocap_pos[self._goal_mocap])
        self._min_error = min(self._min_error, self._error)
        self._travel = math.dist(cube, self.cube_start)
        self._max_force = max(self._max_force, arm_contact_force(model, data, (PUSH_CUBE.name,)))
        self._motion.update(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))
        stage = self._stages.update({"contact": touched, "push": check.in_goal, "settle": check.success})
        flags = frozenset({"off_table"}) if float(cube[2]) < OFF_TABLE_Z else frozenset()
        return TaskStatus(success=check.success, stage=stage, failure_flags=flags)

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """The metrics of the module docstring."""
        return {
            "final_object_error_m": self._error,
            "min_object_error_m": self._min_error,
            "object_travel_m": self._travel,
            "max_contact_force": self._max_force,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }


def _resized_goal(radius_m: float) -> ObjectSpec:
    return ObjectSpec(
        GOAL.name,
        GOAL.shape,
        (radius_m, GOAL_HALF_THICKNESS),
        pos=GOAL.pos,
        rgba=GOAL.rgba,
        movable=False,
        collide=False,
        mocap=True,
    )
