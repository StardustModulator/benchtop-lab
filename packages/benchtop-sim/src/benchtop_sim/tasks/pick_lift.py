# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`pick_lift`: grasp a cube, lift it at least 5 cm and hold it there for 1 s (PLAN §6.2).

**Scene.** One 3 cm, 20 g cube on the table. Each episode puts it at a random spot of the workspace region,
turned by a random angle about the vertical axis (any yaw).

**Success.** The cube is *grasped* and *lifted*, and has stayed both continuously for `hold_s` (1 s) of
simulation time. Grasped is the contact-gated check of `benchtop_sim.grasp`: both jaws touch the cube,
they pinch it from opposite sides, and it touches neither the table nor anything below it. Lifted means
its centre is at least `min_lift_m` (5 cm) above where it rested at the start of the episode. Passing
through the state does not count: losing the grasp, or sinking below 5 cm, for a single control step
restarts the hold. Scooping the cube up on top of the closed gripper, balancing it on a fingertip or
pinning it against the table are not grasps, so they never succeed.

**Stages.** `reach` once the gripper tip (the `gripperframe` site, between the fingertips) comes within
`reach_radius_m` (3 cm) of the cube's centre or a jaw touches the cube; `grasp` once the cube is grasped;
`lift` once it is grasped and lifted; `hold` on success. Each stage counts only after the ones before it.

**Drops.** A drop is the jaws letting go of a grasped cube in the air: the cube was grasped, and now
neither jaw touches it while it is off the table. Lowering the cube onto the table and then opening the
gripper is not a drop. Each drop adds one to `drops` and reports the failure flag `dropped` for that step;
the episode goes on, so the cube may be picked up again.

**Metrics** (after every step; the final step's values describe the episode): `lift_m` (the cube's centre
above its starting height now, metres), `max_lift_m` (the highest it has been), `final_object_error_m` (how
far it is below the 5 cm target now, 0 once at or above it), `drops`, `max_contact_force` (the largest total
contact force between the arm and the table or the cube so far, newtons), `path_length_m` and `joint_jerk`.
A cube that falls off the table reports the failure flag `off_table`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco

from benchtop_sim.grasp import GraspCheck, grasp_check
from benchtop_sim.kinematics import TCP_SITE
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.scene import SceneSpec
from benchtop_sim.stages import StageMachine
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks._shared import (
    CUBE_HALF_EDGE,
    OFF_TABLE_Z,
    arm_contact_force,
    arm_degrees,
    cube_spec,
    flat_point,
    yaw_quat,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from benchtop_sim.regions import Region

__all__ = ["PICK_CUBE", "PICK_LIFT_WORKSPACE", "PickLiftCheck", "PickLiftTask", "pick_lift_check"]

PICK_CUBE: Final = cube_spec("cube", (0.835, 0.369, 0.0, 1.0))  # Okabe-Ito vermillion, "the red cube"
"""The cube to pick: 3 cm, Okabe-Ito vermillion (called red in the instructions)."""

PICK_LIFT_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(
        radius=(0.17, 0.26), yaw_deg=(-35.0, 35.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)
    ),
    outer=Sector(radius=(0.155, 0.29), yaw_deg=(-50.0, 50.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)),
)
"""Where the cube starts: a band in front of the arm where a top-down grasp reaches, and a ring around it."""

_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Pick up the red cube and lift it.",
    "Grasp the red cube and hold it up in the air.",
    "Lift the red cube off the table and hold it there.",
)
_TIME_EPS: Final[float] = 1e-9  # simulation time is a float sum of substeps; forgive rounding in the hold


@dataclass(frozen=True, slots=True)
class PickLiftCheck:
    """The outcome of the `pick_lift` success check for one state.

    Attributes:
        grasp: The grasp check of the cube, with every part (jaws, pinch, table contact, clearance).
        lift_m: Height of the cube's centre above its starting height, metres.
        lifted: Whether `lift_m` reaches the required lift.
        held_s: How long the cube has been grasped and lifted without a break, seconds (0.0 when not).
        success: Whether it has been grasped and lifted for the whole hold window.
    """

    grasp: GraspCheck
    lift_m: float
    lifted: bool
    held_s: float
    success: bool


def pick_lift_check(
    grasp: GraspCheck,
    lift_m: float,
    time: float,
    entered_at: float | None,
    *,
    min_lift_m: float,
    hold_s: float,
) -> tuple[PickLiftCheck, float | None]:
    """The `pick_lift` success condition as a pure function of one state and the hold bookkeeping.

    Args:
        grasp: The grasp check of the cube in this state (`benchtop_sim.grasp.grasp_check`).
        lift_m: Height of the cube's centre above its starting height, metres.
        time: Simulation time of this state, seconds.
        entered_at: Time of the first state of the current unbroken grasped-and-lifted stretch, or `None`
            if the previous state was not grasped and lifted.
        min_lift_m: Required lift, metres.
        hold_s: Required hold, seconds.

    Returns:
        The check, and the `entered_at` to pass with the next state.

    Examples:
        >>> held = GraspCheck(True, True, True, on_table=False, clearance_m=0.06, grasped=True)
        >>> check, entered = pick_lift_check(held, 0.06, 2.0, None, min_lift_m=0.05, hold_s=1.0)
        >>> check.lifted, check.success, entered
        (True, False, 2.0)
        >>> pick_lift_check(held, 0.06, 3.0, entered, min_lift_m=0.05, hold_s=1.0)[0].success
        True
    """
    lifted = lift_m >= min_lift_m
    if not (grasp.grasped and lifted):
        return PickLiftCheck(grasp, lift_m, lifted, held_s=0.0, success=False), None
    start = time if entered_at is None else entered_at
    held = time - start
    return PickLiftCheck(grasp, lift_m, lifted, held, success=held >= hold_s - _TIME_EPS), start


class PickLiftTask(Task):
    """Grasp the cube, lift it and hold it up (see the module docstring).

    Args:
        min_lift_m: How far above its starting height the cube's centre must be, metres.
        hold_s: How long the cube must stay grasped and lifted, seconds of simulation time.
        reach_radius_m: The tip within this distance of the cube's centre reaches the `reach` stage.
        workspace: Where the cube may start. Both sectors must be flat at the cube's centre height.

    Attributes:
        cube_start: Where the cube's centre starts this episode (after `begin_episode`), or `None`.

    Examples:
        >>> PickLiftTask().stages
        ('reach', 'grasp', 'lift', 'hold')
    """

    name: ClassVar[str] = "pick_lift"
    stages: ClassVar[tuple[str, ...]] = ("reach", "grasp", "lift", "hold")
    episode_length: ClassVar[int] = 300
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "lift_m": "Height of the cube's centre above where it started, now, metres.",
            "max_lift_m": "Highest the cube's centre has been above where it started, metres.",
            "final_object_error_m": "How far the cube is below the lift target now, metres (0 once lifted).",
            "drops": "Times the jaws let go of the grasped cube in the air.",
            "max_contact_force": "Largest total force of the arm on the table and cube so far, newtons.",
            "path_length_m": "Distance the gripper tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        min_lift_m: float = 0.05,
        hold_s: float = 1.0,
        reach_radius_m: float = 0.03,
        workspace: Workspace = PICK_LIFT_WORKSPACE,
    ) -> None:
        positive = (("min_lift_m", min_lift_m), ("hold_s", hold_s), ("reach_radius_m", reach_radius_m))
        for name, value in positive:
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"PickLiftTask: `{name}` must be a positive number, got {value!r}.")
        flat_point(workspace.in_distribution, CUBE_HALF_EDGE)
        flat_point(workspace.outer, CUBE_HALF_EDGE)
        self.min_lift_m = float(min_lift_m)
        self.hold_s = float(hold_s)
        self.reach_radius_m = float(reach_radius_m)
        self.workspace = workspace
        self.cube_start: tuple[float, float, float] | None = None
        self._tip_site = -1
        self._cube_body = -1
        self._entered_at: float | None = None
        self._holding = False
        self._drops = 0
        self._lift = 0.0
        self._max_lift = 0.0
        self._max_force = 0.0
        self._motion = MotionTracker()
        self._stages = StageMachine(self.stages)

    def scene_spec(self) -> SceneSpec:
        """The default table with the cube."""
        return SceneSpec(objects=(PICK_CUBE,))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """The cube at a uniform spot of `region` (by area), resting on the table, at a uniform yaw."""
        centre = self.workspace.sample(region, rng)
        yaw = float(rng.uniform(-math.pi, math.pi))
        pos = (float(centre[0]), float(centre[1]), CUBE_HALF_EDGE)
        return InitState(objects={PICK_CUBE.name: ObjectPose(pos, yaw_quat(yaw))})

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record where the cube starts and clear the hold window, the drop count and the metrics."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        self._cube_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PICK_CUBE.name))
        start = data.xpos[self._cube_body]
        self.cube_start = (float(start[0]), float(start[1]), float(start[2]))
        self._entered_at = None
        self._holding = False
        self._drops = 0
        self._lift = 0.0
        self._max_lift = 0.0
        self._max_force = 0.0
        self._stages.reset()
        self._motion.reset(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check grasp, lift and the hold window after one step; count drops; update the metrics."""
        if self.cube_start is None:
            raise RuntimeError("PickLiftTask.evaluate(): call begin_episode() first (reset the environment).")
        cube = data.xpos[self._cube_body]
        tip = data.site_xpos[self._tip_site]
        grasp = grasp_check(model, data, PICK_CUBE.name)
        self._lift = float(cube[2]) - self.cube_start[2]
        self._max_lift = max(self._max_lift, self._lift)
        check, self._entered_at = pick_lift_check(
            grasp,
            self._lift,
            float(data.time),
            self._entered_at,
            min_lift_m=self.min_lift_m,
            hold_s=self.hold_s,
        )
        flags: set[str] = set()
        if grasp.grasped:
            self._holding = True
        elif self._holding and not (grasp.fixed_jaw or grasp.moving_jaw):
            self._holding = False
            if not grasp.on_table and grasp.clearance_m > 0.0:
                self._drops += 1
                flags.add("dropped")
        if float(cube[2]) < OFF_TABLE_Z:
            flags.add("off_table")
        self._max_force = max(self._max_force, arm_contact_force(model, data, (PICK_CUBE.name,)))
        self._motion.update(tip, arm_degrees(data), float(data.time))
        reached = math.dist(tip, cube) <= self.reach_radius_m or grasp.fixed_jaw or grasp.moving_jaw
        stage = self._stages.update(
            {
                "reach": reached,
                "grasp": grasp.grasped,
                "lift": grasp.grasped and check.lifted,
                "hold": check.success,
            }
        )
        return TaskStatus(success=check.success, stage=stage, failure_flags=frozenset(flags))

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """The metrics of the module docstring."""
        return {
            "lift_m": self._lift,
            "max_lift_m": self._max_lift,
            "final_object_error_m": max(0.0, self.min_lift_m - self._lift),
            "drops": float(self._drops),
            "max_contact_force": self._max_force,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }
