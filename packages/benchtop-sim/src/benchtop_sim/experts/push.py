# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted expert for `push`: slide the cube into the goal circle and let go of it.

Cube and goal poses come from `environment_state`. The machine has four phases.

* `approach` moves the closed gripper, jaw axis across the push, to a point behind the cube and descends.
  The path is a minimum-jerk in joint space between the two Cartesian poses.
* `push` drives the tool along the cube–goal direction at constant speed, one local inverse-kinematics
  step at a time, so the stroke can stop the moment the cube arrives. The step is executed even when the
  wrist stops a few centimetres short of the sample; retreating on that residual lets go of the cube. A
  line planned up front, only as long as the cube-to-goal gap, would stop short: the tool starts a standoff
  behind the cube and has to close that gap before the cube moves. If the cube slides off the line, or runs
  ahead of the fingers, the phase ends early.
* `retreat` lifts the gripper back and up so the arm is no longer touching the cube.
* `settle` holds that pose while the cube comes to rest. If the cube is still short of the goal and attempts
  remain, the machine returns to `approach` and pushes again.

The geometry matches `PushOracle` (the motion that the task tests were measured with). The difference is
where the poses come from: the observation, not the simulator.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.experts.base import FSMExpert
from benchtop_sim.experts.frames import tool_down_rotation
from benchtop_sim.experts.gripper import CLOSED
from benchtop_sim.experts.observe import ObservedObject, read_agent, read_objects
from benchtop_sim.experts.planner import SegmentPlayback, Trajectory
from benchtop_sim.kinematics import KinematicChain, arm_lerobot, arm_radians

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["PushExpert"]

FloatArray = npt.NDArray[np.float64]
_UP: Final = np.array([0.0, 0.0, 1.0])
_OBJECTS: Final[tuple[str, ...]] = ("cube", "goal")
_LOST_M: Final[float] = 0.012
_SAME_PLACE_M: Final[float] = 1e-9
_PREGRASP_M: Final[float] = 0.06
_FIRST_APPROACH: Final[int] = 35
_REAIM_APPROACH: Final[int] = 25
_DWELL: Final[int] = 2
_DESCEND: Final[int] = 15
_RETREAT: Final[int] = 12


class PushExpert(FSMExpert):
    """Push the observed cube into the observed goal and back away.

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate. The push speed is converted to metres per step with it.
        object_names: Must be `("cube", "goal")`, the push scene's placeable objects in scene order.
        goal_radius_m: Radius of the goal circle, metres. The push stops where the whole cube fits inside
            it, and no further than `stop_at_m` from the goal centre.
        cube_half_m: Half-edge of the cube, metres. The descent stands off beyond the cube's diagonal.
        push_height_m: Tool height while pushing, metres.
        standoff_m: How far behind the cube's centre the tool descends, metres.
        speed_mps: Speed of the tool along the push, metres per second.
        stop_at_m: Stop once the cube's centre is this close to the goal along the push, metres.
        retry_above_m: Push again if the cube's centre is still further than this from the goal, metres.
        attempts: Most pushes in one episode.

    Raises:
        ValueError: If `object_names` is wrong, a distance is not positive, or the cube cannot fit in the
            goal with the stop margin.
    """

    start_phase: ClassVar[str] = "approach"
    phases: ClassVar[tuple[str, ...]] = ("approach", "push", "retreat", "settle")

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: float,
        object_names: Sequence[str],
        goal_radius_m: float = 0.045,
        cube_half_m: float = 0.015,
        push_height_m: float = 0.012,
        standoff_m: float = 0.045,
        speed_mps: float = 0.08,
        stop_at_m: float = 0.004,
        retry_above_m: float = 0.012,
        attempts: int = 4,
    ) -> None:
        super().__init__(chain, fps=fps, object_names=object_names)
        if self.object_names != _OBJECTS:
            raise ValueError(
                f"PushExpert expects environment_state to list {_OBJECTS} in that order "
                f"(cube, then the goal marker). Got {self.object_names}."
            )
        self.goal_radius_m = _positive("goal_radius_m", goal_radius_m)
        self.cube_half_m = _positive("cube_half_m", cube_half_m)
        self.push_height_m = _positive("push_height_m", push_height_m)
        self.standoff_m = _positive("standoff_m", standoff_m)
        self.speed_mps = _positive("speed_mps", speed_mps)
        requested_stop = _positive("stop_at_m", stop_at_m)
        self.retry_above_m = _positive("retry_above_m", retry_above_m)
        count: object = attempts
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"PushExpert: `attempts` must be an integer of at least 1, got {attempts!r}.")
        attempts = count
        half_diagonal = math.sqrt(2.0) * self.cube_half_m
        if self.standoff_m <= half_diagonal:
            raise ValueError(
                "PushExpert: `standoff_m` must exceed half the cube's diagonal "
                f"({half_diagonal:.4f} m), or the descent starts inside the cube; got {standoff_m!r}."
            )
        # Stop where the whole cube is inside the circle (half a diagonal, plus the requested margin).
        fit = self.goal_radius_m - half_diagonal - requested_stop
        if fit <= 0:
            raise ValueError(
                "PushExpert: the cube cannot sit wholly inside a goal of radius "
                f"{self.goal_radius_m:.4f} m with a {requested_stop:.4f} m margin "
                f"(half the cube's diagonal is {half_diagonal:.4f} m)."
            )
        self.stop_at_m = min(requested_stop, fit)
        self.attempts = attempts
        self.step_m = self.speed_mps / self.fps
        self._attempts_used = 0
        self._action: FloatArray = np.zeros(6)
        self._direction: FloatArray = np.array([1.0, 0.0, 0.0])
        self._rotation: FloatArray = np.eye(3)
        self._behind: FloatArray = np.zeros(3)
        self._tool: FloatArray = np.zeros(3)
        self._play = SegmentPlayback([("approach", Trajectory(np.zeros((1, 6))))])

    def on_reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Forget earlier attempts and plan the first approach from this observation."""
        del info
        self._attempts_used = 0
        self._action = read_agent(obs)
        self._begin_approach(obs)

    def on_enter(self, phase: str, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Plan the segment the machine just entered. `settle` keeps the retreat pose."""
        del info
        if phase == "approach":
            self._begin_approach(obs)
        elif phase == "push":
            self._begin_push(obs)
        elif phase == "retreat":
            self._begin_retreat()

    def tick(self, obs: Mapping[str, object], info: Mapping[str, object]) -> tuple[FloatArray, str | None]:
        """One control step of the current phase, and the phase to enter next, if it changes."""
        del info
        if self.phase == "approach":
            self._action = self._play.pop()
            return self._action, "push" if self._play.finished else None
        if self.phase == "push":
            return self._tick_push(obs)
        if self.phase == "retreat":
            self._action = self._play.pop()
            if not self._play.finished:
                return self._action, None
            if self._centre_error(obs) > self.retry_above_m and self._attempts_used < self.attempts:
                return self._action, "approach"
            return self._action, "settle"
        return self._action, None

    def _tick_push(self, obs: Mapping[str, object]) -> tuple[FloatArray, str | None]:
        """Advance one `step_m` along the line, or retreat when the cube has arrived or left it."""
        if self._lost(obs):
            return self._action, "retreat"
        nxt = self._tool + self.step_m * self._direction
        # The local solution, even when it stops a few centimetres short. Retreating on that residual
        # lets go of the cube; the lost-cube check above is what ends a bad stroke.
        self._action = self.planner.local_step(self._action, nxt, gripper=CLOSED, rotation=self._rotation)
        self._tool = nxt.copy()
        return self._action, None

    def _begin_approach(self, obs: Mapping[str, object]) -> None:
        self._attempts_used += 1
        objects = read_objects(obs, self.object_names)
        direction = _toward(objects["cube"].position, objects["goal"].position)
        behind = np.array(
            [
                objects["cube"].position[0] - self.standoff_m * direction[0],
                objects["cube"].position[1] - self.standoff_m * direction[1],
                self.push_height_m,
            ]
        )
        above = behind + _PREGRASP_M * _UP
        rotation = _push_rotation(direction)
        # From the middle of the limits, as the oracle does: the nearest solution to the current pose
        # can flip the wrist, and the fingers then miss the cube.
        q_down = self.planner.solve(behind, rotation=rotation).q
        q_pre = self.planner.solve(above, rotation=rotation, start_q=q_down).q
        pre = arm_lerobot(q_pre, CLOSED)
        down = arm_lerobot(q_down, CLOSED)
        approach_steps = _FIRST_APPROACH if self._attempts_used == 1 else _REAIM_APPROACH
        self._play = SegmentPlayback(
            [
                (
                    "approach",
                    self.planner.interpolate_joints(
                        self._action, q_pre, gripper=CLOSED, steps=approach_steps
                    ),
                ),
                ("approach", Trajectory.hold(pre, _DWELL, position=above)),
                ("approach", self.planner.interpolate_joints(pre, q_down, gripper=CLOSED, steps=_DESCEND)),
                ("approach", Trajectory.hold(down, _DWELL, position=behind)),
            ]
        )
        self._direction = direction
        self._rotation = rotation
        self._behind = behind
        self._tool = behind.copy()

    def _begin_push(self, obs: Mapping[str, object]) -> None:
        """Put the stroke's tool back on the descent point. The cube decides how far the stroke runs."""
        del obs
        self._tool = self._behind.copy()

    def _begin_retreat(self) -> None:
        away = self._tool - 0.02 * self._direction + _PREGRASP_M * _UP
        config = arm_radians(self._action)
        solved = self.planner.solve(away, rotation=self._rotation, start_q=config)
        self._play = SegmentPlayback(
            [
                (
                    "retreat",
                    self.planner.interpolate_joints(self._action, solved.q, gripper=CLOSED, steps=_RETREAT),
                )
            ]
        )
        self._tool = away

    def _lost(self, obs: Mapping[str, object]) -> bool:
        objects = read_objects(obs, self.object_names)
        offset = objects["cube"].position[:2] - self._tool[:2]
        remaining = float(
            np.dot(objects["goal"].position[:2] - objects["cube"].position[:2], self._direction[:2])
        )
        sideways = abs(float(self._direction[0] * offset[1] - self._direction[1] * offset[0]))
        gap = float(np.hypot(offset[0], offset[1]))
        return remaining <= self.stop_at_m or sideways > _LOST_M or gap > self.standoff_m + _LOST_M

    def _centre_error(self, obs: Mapping[str, object]) -> float:
        objects = read_objects(obs, self.object_names)
        return _distance(objects["cube"], objects["goal"])


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"PushExpert: `{name}` must be a positive finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"PushExpert: `{name}` must be a positive finite number, got {value!r}.")
    return number


def _distance(cube: ObservedObject, goal: ObservedObject) -> float:
    delta = goal.position[:2] - cube.position[:2]
    return float(np.hypot(delta[0], delta[1]))


def _toward(cube: FloatArray, goal: FloatArray) -> FloatArray:
    delta = np.array([goal[0] - cube[0], goal[1] - cube[1], 0.0])
    norm = float(np.linalg.norm(delta))
    if norm < _SAME_PLACE_M:
        raise ValueError(
            "PushExpert: the cube and the goal are in the same place, so there is no push direction. "
            "The task keeps them apart; check `min_goal_distance_m`."
        )
    return delta / norm


def _push_rotation(direction: FloatArray) -> FloatArray:
    """Jaw axis across the push, so the closed fingers meet the cube with their flat side."""
    return tool_down_rotation(math.atan2(float(direction[1]), float(direction[0])) + math.pi / 2.0)
