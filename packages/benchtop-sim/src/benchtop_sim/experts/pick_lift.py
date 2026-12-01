# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted expert for `pick_lift`: grasp the cube from above, lift it and hold.

The cube pose comes from `environment_state`. The motion is the grasp validated in spike A (ADR-022) and
used by `PickLiftOracle`: a top-down pre-grasp, a descent onto the cube with the jaw axis on a face normal,
a close, a lift of 7 cm and a hold. Joint angles minimum-jerk between those poses. The grasp configuration
is solved from the middle of the joint limits, then the pre-grasp and the lift are solved from it; that is
the branch the spike measured, and starting from the current pose can flip the wrist.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np

from benchtop_sim.experts.base import PlaybackExpert
from benchtop_sim.experts.frames import jaw_heading, tool_down_rotation
from benchtop_sim.experts.gripper import CLOSED, OPEN
from benchtop_sim.experts.observe import read_agent, read_objects
from benchtop_sim.experts.planner import Trajectory
from benchtop_sim.kinematics import KinematicChain, arm_lerobot

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["PickLiftExpert"]

_UP: Final = np.array([0.0, 0.0, 1.0])
_OBJECTS: Final[tuple[str, ...]] = ("cube",)
# Steps, matching PickLiftOracle: to pre-grasp, settle, descend, settle, close, squeeze, lift.
_APPROACH: Final[int] = 45
_SETTLE: Final[int] = 5
_DESCEND: Final[int] = 30
_AT_CUBE: Final[int] = 8
_CLOSE: Final[int] = 15
_SQUEEZE: Final[int] = 10
_LIFT: Final[int] = 45


class PickLiftExpert(PlaybackExpert):
    """Pick up the observed cube and hold it in the air.

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: Must be `("cube",)`.
        grasp_height_m: Tool-centre height above the table at the pinch, metres.
        pregrasp_m: How far above the pinch the approach stops, metres.
        lift_m: How far the tool rises after the pinch, metres. It must exceed the task's required lift.

    Raises:
        ValueError: If `object_names` is wrong or a height is not a positive finite number.
    """

    start_phase: ClassVar[str] = "approach"
    phases: ClassVar[tuple[str, ...]] = ("approach", "descend", "close", "lift", "hold")

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: float,
        object_names: Sequence[str],
        grasp_height_m: float = 0.008,
        pregrasp_m: float = 0.06,
        lift_m: float = 0.07,
    ) -> None:
        super().__init__(chain, fps=fps, object_names=object_names)
        if self.object_names != _OBJECTS:
            raise ValueError(
                f"PickLiftExpert expects environment_state to list {_OBJECTS}. Got {self.object_names}."
            )
        self.grasp_height_m = _positive("grasp_height_m", grasp_height_m)
        self.pregrasp_m = _positive("pregrasp_m", pregrasp_m)
        self.lift_m = _positive("lift_m", lift_m)

    def script(self, obs: Mapping[str, object], info: Mapping[str, object]) -> list[tuple[str, Trajectory]]:
        """The open-loop grasp, planned from the cube pose in the first observation."""
        del info
        agent = read_agent(obs)
        cube = read_objects(obs, self.object_names)["cube"]
        heading = jaw_heading(cube.yaw, math.atan2(float(cube.position[1]), float(cube.position[0])))
        rotation = tool_down_rotation(heading)
        grasp = np.array([cube.position[0], cube.position[1], self.grasp_height_m])
        q_grasp = self.planner.solve(grasp, rotation=rotation).q
        q_pre = self.planner.solve(grasp + self.pregrasp_m * _UP, rotation=rotation, start_q=q_grasp).q
        q_lift = self.planner.solve(grasp + self.lift_m * _UP, rotation=rotation, start_q=q_grasp).q
        pre = arm_lerobot(q_pre, OPEN)
        at_open = arm_lerobot(q_grasp, OPEN)
        closed = arm_lerobot(q_grasp, CLOSED)
        lifted = arm_lerobot(q_lift, CLOSED)
        above = grasp + self.pregrasp_m * _UP
        lifted_at = grasp + self.lift_m * _UP
        plan = self.planner
        return [
            ("approach", plan.interpolate_joints(agent, q_pre, gripper=OPEN, steps=_APPROACH)),
            ("approach", Trajectory.hold(pre, _SETTLE, position=above)),
            ("descend", plan.interpolate_joints(pre, q_grasp, gripper=OPEN, steps=_DESCEND)),
            ("descend", Trajectory.hold(at_open, _AT_CUBE, position=grasp)),
            ("close", plan.interpolate_joints(at_open, q_grasp, gripper=CLOSED, steps=_CLOSE)),
            ("close", Trajectory.hold(closed, _SQUEEZE, position=grasp)),
            ("lift", plan.interpolate_joints(closed, q_lift, gripper=CLOSED, steps=_LIFT)),
            ("lift", Trajectory.hold(lifted, 1, position=lifted_at)),
        ]


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"PickLiftExpert: `{name}` must be a positive finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"PickLiftExpert: `{name}` must be a positive finite number, got {value!r}.")
    return number
