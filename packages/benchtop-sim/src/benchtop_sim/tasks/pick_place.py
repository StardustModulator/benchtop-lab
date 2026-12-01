# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`pick_place`: pick up a cube, put it in a box and let go (PLAN §6.2).

**Scene.** One 3 cm, 20 g red cube and an open-top box: an 8 cm square tray, 3 cm tall, with 4 mm walls.
Each episode puts the box at a random spot of the workspace region, turned by a random angle, and the cube at
another random spot at any yaw, at least 1.5 cm clear of the box. Physics never moves the box.

**Success.** The whole cube is inside the box (within its inner walls, from the floor up to `max_height_m`,
4 cm above it), it has been still for 10 consecutive control steps (both its speed and its displacement per
step below 1 cm/s), and no part of the arm touches it. A cube held over the box, still pinched by the
jaws, resting on the rim or stacked on something in the box does not count; neither does a cube that
tunnelled through the floor. The check looks at the outcome: tossing the cube in also succeeds once it
comes to rest inside.

**Stages.** `reach` once the gripper tip (the `gripperframe` site, between the fingertips) comes within
`reach_radius_m` (3 cm) of the cube's centre or a jaw touches the cube; `grasp` once the cube is grasped
(both jaws pinch it and it is off the table); `transport` once it is grasped with its centre over the inside
of the box; `place` once the whole cube is inside the box; `release` on success. Each stage counts only
after the ones before it.

**Drops.** A drop is the jaws letting go of the grasped cube in the air anywhere but over the inside of the
box. Setting the cube down on the table and opening the gripper is not a drop. Each drop adds one to
`drops` and reports the failure flag `dropped` for that step; the episode goes on.

**Metrics** (after every step; the final step's values describe the episode): `final_object_error_m` (the
cube's centre to the box's centre in the table plane now, metres), `min_object_error_m` (the closest it has
been), `drops`, `max_contact_force` (the largest total contact force between the arm and the table, the cube
or the box so far, newtons), `path_length_m` and `joint_jerk`. A cube that falls off the table reports the
failure flag `off_table`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco

from benchtop_sim.builder import mocap_id
from benchtop_sim.contacts import ROBOT, touching
from benchtop_sim.grasp import grasp_check
from benchtop_sim.kinematics import TCP_SITE
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.placement import RestingTracker, in_region
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.scene import SceneSpec
from benchtop_sim.stages import StageMachine
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks._box import BOX, DropCounter, box_region, over_box, sample_layout, supported
from benchtop_sim.tasks._shared import (
    CUBE_HALF_EDGE,
    OFF_TABLE_Z,
    arm_contact_force,
    arm_degrees,
    flat_point,
    horizontal_distance,
    yaw_quat,
)
from benchtop_sim.tasks.pick_lift import PICK_CUBE

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from benchtop_sim.regions import Region

__all__ = ["PICK_PLACE_WORKSPACE", "PickPlaceTask", "PlaceCheck", "place_check"]

PICK_PLACE_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(
        radius=(0.17, 0.27), yaw_deg=(-45.0, 45.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)
    ),
    outer=Sector(radius=(0.155, 0.29), yaw_deg=(-60.0, 60.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)),
)
"""Where the cube and the box centre go: a band in front of the arm, and a ring around it."""

_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Put the red cube in the box.",
    "Pick up the red cube and place it in the box.",
    "Move the red cube into the box.",
)


@dataclass(frozen=True, slots=True)
class PlaceCheck:
    """The outcome of a placement check for one state.

    Attributes:
        in_box: Whether the whole cube is inside the box's placement region.
        resting: Whether the cube has been still for the whole resting window.
        released: Whether no part of the arm touches the cube.
        success: All three.
    """

    in_box: bool
    resting: bool
    released: bool
    success: bool


def place_check(*, in_box: bool, resting: bool, released: bool) -> PlaceCheck:
    """The `pick_place` success condition: the whole cube in the box, at rest, and let go.

    Examples:
        >>> place_check(in_box=True, resting=True, released=False).success
        False
        >>> place_check(in_box=True, resting=True, released=True).success
        True
    """
    return PlaceCheck(in_box, resting, released, success=in_box and resting and released)


class PickPlaceTask(Task):
    """Pick up the cube and leave it in the box (see the module docstring).

    Args:
        max_height_m: Top of the placement region above the box's floor, metres: a cube higher is not in it.
        box_gap_m: Smallest gap between the cube and the box at the start, metres (holds at any yaw).
        reach_radius_m: The tip within this distance of the cube's centre reaches the `reach` stage.
        workspace: Where the cube and the box centre may go. Both sectors must be flat at the cube's
            centre height.

    Attributes:
        place_region: The placement region, in the box's frame so it follows the box each episode.
        cube_start: Where the cube's centre starts this episode (after `begin_episode`), or `None`.
        box_pos: Where the box's centre is this episode (after `sample_init`), or `None`.

    Examples:
        >>> PickPlaceTask().stages
        ('reach', 'grasp', 'transport', 'place', 'release')
    """

    name: ClassVar[str] = "pick_place"
    stages: ClassVar[tuple[str, ...]] = ("reach", "grasp", "transport", "place", "release")
    episode_length: ClassVar[int] = 450
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "final_object_error_m": "Cube centre to box centre in the table plane now, metres.",
            "min_object_error_m": "Closest the cube's centre has come to the box's centre, metres.",
            "drops": "Times the jaws let go of the grasped cube in the air, away from the box.",
            "max_contact_force": "Largest total force of the arm on the table, cube and box so far, newtons.",
            "path_length_m": "Distance the gripper tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        max_height_m: float = 0.04,
        box_gap_m: float = 0.015,
        reach_radius_m: float = 0.03,
        workspace: Workspace = PICK_PLACE_WORKSPACE,
    ) -> None:
        for name, value in (("box_gap_m", box_gap_m), ("reach_radius_m", reach_radius_m)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"PickPlaceTask: `{name}` must be a positive number, got {value!r}.")
        try:
            self.place_region = box_region(max_height_m)
        except ValueError as error:
            raise ValueError(f"PickPlaceTask: {error}") from None
        flat_point(workspace.in_distribution, CUBE_HALF_EDGE)
        flat_point(workspace.outer, CUBE_HALF_EDGE)
        self.max_height_m = float(max_height_m)
        self.box_gap_m = float(box_gap_m)
        self.reach_radius_m = float(reach_radius_m)
        self.workspace = workspace
        self.cube_start: tuple[float, float, float] | None = None
        self.box_pos: tuple[float, float, float] | None = None
        self._tip_site = -1
        self._cube_body = -1
        self._box_mocap = -1
        self._resting = RestingTracker(PICK_CUBE.name)
        self._drops = DropCounter()
        self._stages = StageMachine(self.stages)
        self._motion = MotionTracker()
        self._error = math.inf
        self._min_error = math.inf
        self._max_force = 0.0

    def scene_spec(self) -> SceneSpec:
        """The default table with the cube and the box."""
        return SceneSpec(objects=(PICK_CUBE, BOX))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """The box and the cube at uniform spots of `region`, `box_gap_m` apart; see `sample_layout`.

        Raises:
            RuntimeError: If no layout fits (a region too small for the gap).
        """
        layout = sample_layout(self.workspace, region, rng, cubes=1, box_gap_m=self.box_gap_m, cube_gap_m=0.0)
        (x, y, yaw), *_ = layout.cubes
        self.box_pos = (*layout.box, BOX.pos[2])
        return InitState(
            objects={
                PICK_CUBE.name: ObjectPose((x, y, CUBE_HALF_EDGE), yaw_quat(yaw)),
                BOX.name: ObjectPose(self.box_pos, yaw_quat(layout.box_yaw)),
            }
        )

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record where the cube and the box are; clear the windows, the drop count, stages and metrics."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        self._cube_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PICK_CUBE.name))
        self._box_mocap = mocap_id(model, BOX.name)
        start = data.xpos[self._cube_body]
        box = data.mocap_pos[self._box_mocap]
        self.cube_start = (float(start[0]), float(start[1]), float(start[2]))
        self.box_pos = (float(box[0]), float(box[1]), float(box[2]))
        self._resting.reset(model, data)
        self._drops.reset()
        self._stages.reset()
        self._motion.reset(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))
        self._error = horizontal_distance(start, box)
        self._min_error = self._error
        self._max_force = 0.0

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check grasp, the box region, the resting window and contact; count drops; update the metrics."""
        if self.cube_start is None:
            raise RuntimeError(
                "PickPlaceTask.evaluate(): call begin_episode() first (reset the environment)."
            )
        cube = data.xpos[self._cube_body]
        tip = data.site_xpos[self._tip_site]
        grasp = grasp_check(model, data, PICK_CUBE.name)
        above = over_box(model, data, PICK_CUBE.name)
        check = place_check(
            in_box=in_region(model, data, PICK_CUBE.name, self.place_region, whole=True),
            resting=self._resting.update(model, data),
            released=not touching(model, data, PICK_CUBE.name, ROBOT),
        )
        flags: set[str] = set()
        if self._drops.update(
            grasp, over_inside=above, supported=partial(supported, model, data, PICK_CUBE.name)
        ):
            flags.add("dropped")
        if float(cube[2]) < OFF_TABLE_Z:
            flags.add("off_table")
        self._error = horizontal_distance(cube, data.mocap_pos[self._box_mocap])
        self._min_error = min(self._min_error, self._error)
        self._max_force = max(self._max_force, arm_contact_force(model, data, (PICK_CUBE.name, BOX.name)))
        self._motion.update(tip, arm_degrees(data), float(data.time))
        reached = math.dist(tip, cube) <= self.reach_radius_m or grasp.fixed_jaw or grasp.moving_jaw
        stage = self._stages.update(
            {
                "reach": reached,
                "grasp": grasp.grasped,
                "transport": grasp.grasped and above,
                "place": check.in_box,
                "release": check.success,
            }
        )
        return TaskStatus(success=check.success, stage=stage, failure_flags=frozenset(flags))

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """The metrics of the module docstring."""
        return {
            "final_object_error_m": self._error,
            "min_object_error_m": self._min_error,
            "drops": float(self._drops.drops),
            "max_contact_force": self._max_force,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }
