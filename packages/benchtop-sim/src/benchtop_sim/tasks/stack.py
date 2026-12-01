# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`stack`: put the red cube on top of the blue cube and let go (PLAN §6.2).

**Scene.** Two 3 cm, 20 g cubes: the red one to move (the *top* cube) and the blue one to stack it on (the
*base* cube). Each episode puts both at random spots of the workspace region, at any yaw, at least
`cube_gap_m` (3 cm) apart so the open jaws fit between them. Both cubes are free: the base can be pushed or
knocked over like any other object.

**Success.** The red cube sits on the blue one: its centre is within `align_tolerance_m` (1 cm) of the blue
cube's centre in the table plane (*aligned*), one cube edge above it give or take 4 mm, both cubes lie flat (a
face within 10° of level), they touch, and the blue cube stands on the table, its lowest point within 2 mm of
the table top, neither raised nor sunk into it (*seated*). The red cube has been still for 10 consecutive
control steps (speed and displacement per step below 1 cm/s) and no part of the arm touches either cube
(*released*). Alignment is measured between the centres only: the red cube may be turned to any yaw on top. A
red cube held over the blue one, still in the jaws, hovering, leaning on its edge, sunk into it, offset by
more than the tolerance, or under the blue one does not count.

**Stages.** `reach` once the gripper tip (the `gripperframe` site, between the fingertips) comes within
`reach_radius_m` (3 cm) of the red cube's centre or a jaw touches it; `grasp` once the red cube is grasped
(both jaws pinch it and it is off the table); `transport` once it is grasped with its centre over the blue
cube's top face (within half an edge of the blue cube's centre in the table plane); `align` once it is
aligned and seated, held or not; `release` on success. Each stage counts only after the ones before it.

**Drops.** A drop is the jaws letting go of the grasped red cube in the air anywhere but over the blue
cube's top face. Setting it down first (on the table or the blue cube) and then opening is not a drop. Each
drop adds one to `drops` and reports the failure flag `dropped` for that step; the episode goes on.

**Metrics** (after every step; the final step's values describe the episode): `final_object_error_m` (the
red cube's centre to the blue cube's centre in the table plane now, metres: the alignment error),
`min_object_error_m` (the closest it has been), `base_displacement_m` (the furthest the blue cube's centre has
been from where it started, in the table plane), `drops`, `max_contact_force` (the largest total
contact force between the arm and the table or either cube so far, newtons), `path_length_m` and
`joint_jerk`. A cube that falls off the table reports the failure flag `off_table`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.contacts import ROBOT, resolve, touching
from benchtop_sim.extent import lowest_point_z, table_top_z
from benchtop_sim.grasp import grasp_check
from benchtop_sim.kinematics import TCP_SITE
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.placement import RestingTracker
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.scene import SceneSpec
from benchtop_sim.stages import StageMachine
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks._box import CUBE_HALF_DIAGONAL, DropCounter, supported
from benchtop_sim.tasks._shared import (
    CUBE_HALF_EDGE,
    OFF_TABLE_Z,
    arm_contact_force,
    arm_degrees,
    flat_point,
    horizontal_distance,
    yaw_quat,
)
from benchtop_sim.tasks.sort import SORT_CUBES

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from benchtop_sim.regions import Region

__all__ = [
    "BASE_CUBE",
    "STACK_WORKSPACE",
    "TOP_CUBE",
    "StackCheck",
    "StackPose",
    "StackTask",
    "flat_tilt_deg",
    "stack_check",
    "stack_pose",
]

TOP_CUBE: Final = SORT_CUBES["red"]
"""The cube to move: Okabe-Ito vermillion, "the red cube" (body `cube_red`)."""

BASE_CUBE: Final = SORT_CUBES["blue"]
"""The cube to stack on: Okabe-Ito blue, "the blue cube" (body `cube_blue`)."""

STACK_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(
        radius=(0.17, 0.27), yaw_deg=(-45.0, 45.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)
    ),
    outer=Sector(radius=(0.155, 0.29), yaw_deg=(-60.0, 60.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)),
)
"""Where the two cubes start: a band in front of the arm, and a ring around it (as `pick_place`)."""

SEAT_TOLERANCE_M: Final[float] = 0.004
"""How far the red cube's centre may be from one cube edge above the blue one's, vertically, metres."""

MAX_TILT_DEG: Final[float] = 10.0
"""Largest tilt of a cube that still lies flat: the angle from level of its most nearly level face."""

BASE_ON_TABLE_M: Final[float] = 0.002
"""The blue cube stands on the table when its lowest point is within this far of the table top, metres.

Either way: above it the cube hovers or rests on something else; below it the cube has sunk into the table
or fallen past it (PLAN §6.3: tunnelling never counts). MuJoCo's contact softness sinks a resting cube by
about 0.1 mm, well inside the band."""

_MAX_TRIES: Final[int] = 2_000

_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Stack the red cube on the blue cube.",
    "Put the red cube on top of the blue cube.",
    "Place the red cube on the blue cube.",
)


def flat_tilt_deg(rotation: npt.ArrayLike) -> float:
    """How far a cube is from lying flat: the angle between world up and its nearest face normal, degrees.

    A cube looks the same on each of its faces, so any face pointing up counts as flat.

    Args:
        rotation: The cube body's 3x3 rotation matrix (or its 9 values, as `MjData.xmat` stores it).

    Examples:
        >>> round(flat_tilt_deg(np.eye(3)), 6)
        0.0
        >>> c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
        >>> round(flat_tilt_deg([[1, 0, 0], [0, c, -s], [0, s, c]]), 6)
        30.0
    """
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    nearest = min(1.0, float(np.max(np.abs(matrix[2]))))  # z components of the three body axes
    return math.degrees(math.acos(nearest))


@dataclass(frozen=True, slots=True)
class StackPose:
    """Where the red cube is relative to the blue one, and how both lie (all from true state).

    Attributes:
        offset_m: Red centre to blue centre in the table plane, metres.
        height_m: Red centre's height above the blue centre, metres (one cube edge when stacked).
        top_tilt_deg: The red cube's tilt from lying flat (`flat_tilt_deg`).
        base_tilt_deg: The blue cube's tilt from lying flat.
        base_clearance_m: Height of the blue cube's lowest point above the table top, metres (negative
            when it has sunk into the table or fallen below it).
        touching: Whether the two cubes touch.
    """

    offset_m: float
    height_m: float
    top_tilt_deg: float
    base_tilt_deg: float
    base_clearance_m: float
    touching: bool

    def over_base(self) -> bool:
        """Whether the red centre is over the blue cube's top face (within half an edge, in the plane)."""
        return self.offset_m <= CUBE_HALF_EDGE

    def seated(self) -> bool:
        """Whether the red cube rests flat on the blue one, which stands flat on (not in) the table."""
        return (
            self.touching
            and abs(self.height_m - 2.0 * CUBE_HALF_EDGE) <= SEAT_TOLERANCE_M
            and self.top_tilt_deg <= MAX_TILT_DEG
            and self.base_tilt_deg <= MAX_TILT_DEG
            and abs(self.base_clearance_m) <= BASE_ON_TABLE_M
        )


def stack_pose(model: mujoco.MjModel, data: mujoco.MjData, top: str, base: str) -> StackPose:
    """Measure the `StackPose` of cube `top` on cube `base` in the current state.

    Raises:
        KeyError: If either body is not in the model.
    """
    upper, lower = data.body(top), data.body(base)
    return StackPose(
        offset_m=horizontal_distance(upper.xpos, lower.xpos),
        height_m=float(upper.xpos[2] - lower.xpos[2]),
        top_tilt_deg=flat_tilt_deg(upper.xmat),
        base_tilt_deg=flat_tilt_deg(lower.xmat),
        base_clearance_m=lowest_point_z(model, data, base) - table_top_z(model, data),
        touching=touching(model, data, top, base),
    )


@dataclass(frozen=True, slots=True)
class StackCheck:
    """The outcome of a stacking check for one state.

    Attributes:
        aligned: Whether the red centre is within the alignment tolerance of the blue one, in the plane.
        seated: Whether the red cube rests flat on the blue one, standing flat on the table.
        resting: Whether the red cube has been still for the whole resting window.
        released: Whether no part of the arm touches either cube.
        success: All four.
    """

    aligned: bool
    seated: bool
    resting: bool
    released: bool
    success: bool


def stack_check(*, aligned: bool, seated: bool, resting: bool, released: bool) -> StackCheck:
    """The `stack` success condition: aligned, seated, at rest and let go.

    Examples:
        >>> stack_check(aligned=True, seated=True, resting=True, released=False).success
        False
        >>> stack_check(aligned=True, seated=True, resting=True, released=True).success
        True
    """
    return StackCheck(aligned, seated, resting, released, success=aligned and seated and resting and released)


class StackTask(Task):
    """Stack the red cube on the blue cube (see the module docstring).

    Args:
        align_tolerance_m: Largest distance between the two centres in the table plane that still counts
            as aligned, metres; at most half a cube edge (1.5 cm), beyond which the red cube overhangs its
            own centre of mass.
        cube_gap_m: Smallest gap between the two cubes at the start, metres (holds at any yaw).
        reach_radius_m: The tip within this distance of the red cube's centre reaches the `reach` stage.
        workspace: Where the two cubes may start. Both sectors must be flat at the cube's centre height.

    Attributes:
        top_start: Where the red cube's centre starts this episode (after `begin_episode`), or `None`.
        base_start: Where the blue cube's centre starts this episode (after `begin_episode`), or `None`.

    Examples:
        >>> StackTask().stages
        ('reach', 'grasp', 'transport', 'align', 'release')
    """

    name: ClassVar[str] = "stack"
    stages: ClassVar[tuple[str, ...]] = ("reach", "grasp", "transport", "align", "release")
    episode_length: ClassVar[int] = 450
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "final_object_error_m": "Red cube centre to blue cube centre in the table plane now, metres.",
            "min_object_error_m": "Closest the red cube's centre has come to the blue cube's, metres.",
            "base_displacement_m": (
                "Furthest the blue cube has moved from its start, in the table plane, metres."
            ),
            "drops": "Times the jaws let go of the grasped red cube in the air, away from the blue cube.",
            "max_contact_force": "Largest total force of the arm on the table and cubes so far, newtons.",
            "path_length_m": "Distance the gripper tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        align_tolerance_m: float = 0.01,
        cube_gap_m: float = 0.03,
        reach_radius_m: float = 0.03,
        workspace: Workspace = STACK_WORKSPACE,
    ) -> None:
        for name, value in (("cube_gap_m", cube_gap_m), ("reach_radius_m", reach_radius_m)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"StackTask: `{name}` must be a positive number, got {value!r}.")
        if not (math.isfinite(align_tolerance_m) and 0 < align_tolerance_m <= CUBE_HALF_EDGE):
            raise ValueError(
                f"StackTask: `align_tolerance_m` must be in (0, {CUBE_HALF_EDGE}] metres (half a cube edge: "
                f"further off, the red cube would overhang its centre of mass), got {align_tolerance_m!r}."
            )
        flat_point(workspace.in_distribution, CUBE_HALF_EDGE)
        flat_point(workspace.outer, CUBE_HALF_EDGE)
        self.align_tolerance_m = float(align_tolerance_m)
        self.cube_gap_m = float(cube_gap_m)
        self.reach_radius_m = float(reach_radius_m)
        self.workspace = workspace
        self.top_start: tuple[float, float, float] | None = None
        self.base_start: tuple[float, float, float] | None = None
        self._tip_site = -1
        self._resting = RestingTracker(TOP_CUBE.name)
        self._drops = DropCounter()
        self._stages = StageMachine(self.stages)
        self._motion = MotionTracker()
        self._error = math.inf
        self._min_error = math.inf
        self._base_moved = 0.0
        self._max_force = 0.0

    def scene_spec(self) -> SceneSpec:
        """The default table with the red and the blue cube."""
        return SceneSpec(objects=(TOP_CUBE, BASE_CUBE))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """Both cubes at uniform spots of `region`, `cube_gap_m` apart at any yaw, then random yaws.

        Raises:
            RuntimeError: If no layout fits (a region too small for the gap).
        """
        apart = 2.0 * CUBE_HALF_DIAGONAL + self.cube_gap_m
        for _ in range(_MAX_TRIES):
            top = self.workspace.sample(region, rng)
            base = self.workspace.sample(region, rng)
            if horizontal_distance(top, base) >= apart:
                break
        else:
            raise RuntimeError(
                f"StackTask: found no layout of the two cubes {self.cube_gap_m} m apart in the {region!r} "
                f"region after {_MAX_TRIES} tries: the region is too small. Check `workspace`, `cube_gap_m`."
            )
        yaws = rng.uniform(-math.pi, math.pi, size=2)
        return InitState(
            objects={
                TOP_CUBE.name: ObjectPose((float(top[0]), float(top[1]), CUBE_HALF_EDGE), yaw_quat(yaws[0])),
                BASE_CUBE.name: ObjectPose(
                    (float(base[0]), float(base[1]), CUBE_HALF_EDGE), yaw_quat(yaws[1])
                ),
            }
        )

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record where both cubes start; clear the window, the drop count, stages and metrics."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        top, base = data.body(TOP_CUBE.name).xpos, data.body(BASE_CUBE.name).xpos
        self.top_start = (float(top[0]), float(top[1]), float(top[2]))
        self.base_start = (float(base[0]), float(base[1]), float(base[2]))
        self._resting.reset(model, data)
        self._drops.reset()
        self._stages.reset()
        self._motion.reset(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))
        self._error = horizontal_distance(top, base)
        self._min_error = self._error
        self._base_moved = 0.0
        self._max_force = 0.0

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check grasp, alignment, seating, the resting window and contact; count drops; update metrics."""
        if self.top_start is None or self.base_start is None:
            raise RuntimeError("StackTask.evaluate(): call begin_episode() first (reset the environment).")
        top, base = data.body(TOP_CUBE.name).xpos, data.body(BASE_CUBE.name).xpos
        tip = data.site_xpos[self._tip_site]
        grasp = grasp_check(model, data, TOP_CUBE.name)
        pose = stack_pose(model, data, TOP_CUBE.name, BASE_CUBE.name)
        check = stack_check(
            aligned=pose.offset_m <= self.align_tolerance_m,
            seated=pose.seated(),
            resting=self._resting.update(model, data),
            released=not touching(model, data, resolve(model, TOP_CUBE.name, BASE_CUBE.name), ROBOT),
        )
        flags: set[str] = set()
        if self._drops.update(
            grasp, over_inside=pose.over_base(), supported=partial(supported, model, data, TOP_CUBE.name)
        ):
            flags.add("dropped")
        if min(float(top[2]), float(base[2])) < OFF_TABLE_Z:
            flags.add("off_table")
        self._error = pose.offset_m
        self._min_error = min(self._min_error, self._error)
        self._base_moved = max(self._base_moved, horizontal_distance(base, self.base_start))
        self._max_force = max(
            self._max_force, arm_contact_force(model, data, (TOP_CUBE.name, BASE_CUBE.name))
        )
        self._motion.update(tip, arm_degrees(data), float(data.time))
        reached = math.dist(tip, top) <= self.reach_radius_m or grasp.fixed_jaw or grasp.moving_jaw
        stage = self._stages.update(
            {
                "reach": reached,
                "grasp": grasp.grasped,
                "transport": grasp.grasped and pose.over_base(),
                "align": check.aligned and check.seated,
                "release": check.success,
            }
        )
        return TaskStatus(success=check.success, stage=stage, failure_flags=frozenset(flags))

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """The metrics of the module docstring."""
        return {
            "final_object_error_m": self._error,
            "min_object_error_m": self._min_error,
            "base_displacement_m": self._base_moved,
            "drops": float(self._drops.drops),
            "max_contact_force": self._max_force,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }
