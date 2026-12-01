# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Hand-built oracle policies for `stack` and `obstacle_place` (see `benchtop_sim.oracles`).

Like the other oracles they read the true state and exist only to prove every episode solvable in the
tests; they are not curriculum experts and are not exported to EnvHub.

- `StackOracle`: the `PickLiftOracle` grasp of the red cube, carry it over the blue cube high enough to
  clear it, turn the jaws to the blue cube's faces (so the red cube lands square on it), lower until it
  almost touches, open and back away.
- `ObstacleOracle`: grasp the cube with the jaws along the wall, lift it a little, carry it sideways past one
  end of the wall (`side="left"` or `"right"`: the wall frame's `+v` or `-v` end, see `benchtop_sim.route`),
  then to the far side, over the goal circle, lower, open and back away. The tests use it to check `route`
  on real trajectories.

Examples:
    >>> from benchtop_sim import BenchtopEnv, EnvConfig, StackTask
    >>> env = BenchtopEnv(StackTask(), EnvConfig(cameras=()))
    >>> oracle = StackOracle(env)
    >>> obs, info = env.reset(seed=3)
    >>> oracle.reset(obs)
    >>> while True:
    ...     obs, reward, terminated, truncated, info = env.step(oracle.act(obs))
    ...     if terminated or truncated:
    ...         break
    >>> info["is_success"]
    True
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, Literal

import mujoco
import numpy as np

from benchtop_sim._oracle_geometry import CLOSED, OPEN, UP, clear_heading, jaw_heading, segments
from benchtop_sim.constructed import set_arm
from benchtop_sim.contacts import ROBOT, resolve
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation, yaw_of
from benchtop_sim.tasks._wall import WALL_HALF_EXTENTS, wall_frame
from benchtop_sim.tasks.obstacle_place import OBSTACLE_CUBE, ObstaclePlaceTask
from benchtop_sim.tasks.push import GOAL
from benchtop_sim.tasks.stack import BASE_CUBE, TOP_CUBE, StackTask

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv

    FloatArray = npt.NDArray[np.float64]

__all__ = ["ObstacleOracle", "StackOracle"]

_LIFT_ABOVE_M: Final[float] = 0.06


class _Planned:
    """A joint-space plan made at reset and played back one row per step."""

    def __init__(self, env: BenchtopEnv) -> None:
        self._env = env
        self._ik = DampedLeastSquaresIK(so101_chain(env.model))
        self._plan: FloatArray = np.zeros((0, 6))
        self._step = 0

    def _play(self, obs: Mapping[str, object], moves: list[tuple[FloatArray, int]]) -> None:
        self._plan = segments(np.asarray(obs["agent_pos"], dtype=np.float64), moves)
        self._step = 0

    def act(self, obs: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The next joint target; the last one is repeated once the plan runs out."""
        del obs
        row: FloatArray = self._plan[min(self._step, len(self._plan) - 1)]
        self._step += 1
        return row.astype(np.float32)


class StackOracle(_Planned):
    """Solves `stack` from the true poses of both cubes (see the module docstring).

    Args:
        env: An environment running `StackTask`.
        grasp_height_m: Height of the tool-centre point above the table at the grasp, metres.
        carry_height_m: Height of the tool-centre point while carrying the red cube, metres.
        release_height_m: Height of the tool-centre point when the jaws open over the blue cube, metres.
        back_away_m: How far above the carry height the open jaws rise at the end, metres (the fingertips
            would graze the top of the stack at the carry height).

    Raises:
        TypeError: If the environment does not run `StackTask`.
    """

    # Steps per segment: to pre-grasp, settle, descend, settle, close, squeeze, lift, carry, settle, lower,
    # settle, open, back away, hold.
    SEGMENTS: Final[tuple[int, ...]] = (45, 5, 30, 8, 15, 10, 30, 60, 10, 25, 8, 15, 25, 30)

    def __init__(
        self,
        env: BenchtopEnv,
        *,
        grasp_height_m: float = 0.008,
        carry_height_m: float = 0.06,
        release_height_m: float = 0.04,
        back_away_m: float = 0.025,
    ) -> None:
        if not isinstance(env.task_def, StackTask):
            raise TypeError(f"StackOracle needs a StackTask environment, got task {env.task!r}.")
        super().__init__(env)
        self.grasp_height_m = grasp_height_m
        self.carry_height_m = carry_height_m
        self.release_height_m = release_height_m
        self.back_away_m = back_away_m

    def reset(self, obs: Mapping[str, object]) -> None:
        """Plan the episode's trajectory from its first observation and the true poses."""
        data = self._env.data
        top, top_yaw = data.body(TOP_CUBE.name).xpos.copy(), yaw_of(data.body(TOP_CUBE.name).xquat)
        base, base_yaw = data.body(BASE_CUBE.name).xpos.copy(), yaw_of(data.body(BASE_CUBE.name).xquat)
        at_top = top_down_rotation(clear_heading(top_yaw, top, base))
        at_base = top_down_rotation(jaw_heading(base_yaw, math.atan2(base[1], base[0])))
        grasp = np.array([top[0], top[1], self.grasp_height_m])
        over = np.array([base[0], base[1], self.carry_height_m])
        q_grasp = self._ik.solve(IKTarget(grasp, rotation=at_top))
        q_pre = self._ik.solve(IKTarget(grasp + _LIFT_ABOVE_M * UP, rotation=at_top), start=q_grasp.q)
        q_lift = self._ik.solve(
            IKTarget(np.array([*grasp[:2], self.carry_height_m]), rotation=at_top), start=q_grasp.q
        )
        q_over = self._ik.solve(IKTarget(over, rotation=at_base), start=q_lift.q)
        q_low = self._ik.solve(
            IKTarget(np.array([*over[:2], self.release_height_m]), rotation=at_base), start=q_over.q
        )
        pre, at = q_pre.lerobot(OPEN), q_grasp.lerobot(OPEN)
        closed, lifted = q_grasp.lerobot(CLOSED), q_lift.lerobot(CLOSED)
        carried, lowered = q_over.lerobot(CLOSED), q_low.lerobot(CLOSED)
        q_away = self._ik.solve(IKTarget(over + self.back_away_m * UP, rotation=at_base), start=q_over.q)
        released, away = q_low.lerobot(OPEN), q_away.lerobot(OPEN)
        targets = (pre, pre, at, at, closed, closed, lifted, carried, carried, lowered, lowered, released)
        self._play(obs, list(zip((*targets, away, away), self.SEGMENTS, strict=True)))


class ObstacleOracle(_Planned):
    """Solves `obstacle_place` by carrying the cube around one end of the wall (see the module docstring).

    Args:
        env: An environment running `ObstaclePlaceTask`.
        side: Which end of the wall to go around: `"left"` (the wall frame's `+v` end, on the arm's left) or
            `"right"`.
        grasp_height_m: Height of the tool-centre point above the table at the grasp, metres.
        carry_height_m: Height of the tool-centre point while carrying the cube, metres (below the wall's
            top, so only going around the wall gets the cube to the far side).
        release_height_m: Height of the tool-centre point when the jaws open over the goal, metres.
        clearance_m: How far beyond the end of the wall the cube's centre passes, metres.
        opening: Gripper opening on the approach (LeRobot 0-100); the open moving jaw reaches further along
            the jaw axis the wider it opens.

    Raises:
        TypeError: If the environment does not run `ObstaclePlaceTask`.
        ValueError: If `side` is neither `"left"` nor `"right"`.
    """

    # Steps per segment: to pre-grasp, settle, descend, settle, close, squeeze, lift, aside, past the wall,
    # over the goal, settle, lower, settle, open, back away, hold.
    SEGMENTS: Final[tuple[int, ...]] = (45, 5, 30, 8, 15, 10, 20, 35, 40, 35, 8, 15, 5, 15, 20, 30)

    def __init__(
        self,
        env: BenchtopEnv,
        *,
        side: Literal["left", "right"] = "left",
        grasp_height_m: float = 0.008,
        carry_height_m: float = 0.035,
        release_height_m: float = 0.014,
        clearance_m: float = 0.055,
        opening: float = 35.0,
    ) -> None:
        if not isinstance(env.task_def, ObstaclePlaceTask):
            raise TypeError(f"ObstacleOracle needs an ObstaclePlaceTask environment, got task {env.task!r}.")
        if side not in {"left", "right"}:
            raise ValueError(f"ObstacleOracle: `side` must be 'left' or 'right', got {side!r}.")
        super().__init__(env)
        self.side = side
        self.grasp_height_m = grasp_height_m
        self.carry_height_m = carry_height_m
        self.release_height_m = release_height_m
        self.clearance_m = clearance_m
        self.opening = opening

    def reset(self, obs: Mapping[str, object]) -> None:
        """Plan the episode's trajectory from its first observation and the true poses."""
        data = self._env.data
        frame = wall_frame(data)
        cube, cube_yaw = (
            data.body(OBSTACLE_CUBE.name).xpos.copy(),
            yaw_of(data.body(OBSTACLE_CUBE.name).xquat),
        )
        goal = data.body(GOAL.name).xpos.copy()
        sign = 1.0 if self.side == "left" else -1.0
        # The gripper is narrow across its jaw axis (about 1.6 cm each side) and long along it (2 to 5 cm past
        # each fingertip): grasp across the cube faces nearest the wall's length, the moving jaw toward the
        # route's side, and carry with the jaw axis along the wall, so the gripper never reaches toward it.
        side_heading = frame.yaw + sign * math.pi / 2.0
        carry = top_down_rotation(side_heading)
        grasp = np.array([cube[0], cube[1], self.grasp_height_m])
        # Close to the base one wrist roll can swing the wrist camera's mount into the shoulder: then turn
        # the jaws round (the moving jaw toward the other end of the wall; still along the wall).
        jaws = top_down_rotation(jaw_heading(cube_yaw, side_heading))
        q_grasp = self._ik.solve(IKTarget(grasp, rotation=jaws))
        if self._self_contact(q_grasp.lerobot(self.opening)):
            jaws = top_down_rotation(jaw_heading(cube_yaw, side_heading + math.pi))
            q_grasp = self._ik.solve(IKTarget(grasp, rotation=jaws))
        aside_v = sign * (WALL_HALF_EXTENTS[1] + self.clearance_m)
        start_u = float(frame.to_local(cube)[0, 0])
        goal_u = float(frame.to_local(goal)[0, 0])
        aside = frame.to_world(start_u, aside_v, self.carry_height_m)
        past = frame.to_world(goal_u, aside_v, self.carry_height_m)
        over = np.array([goal[0], goal[1], self.carry_height_m])
        q_pre = self._ik.solve(IKTarget(grasp + _LIFT_ABOVE_M * UP, rotation=jaws), start=q_grasp.q)
        q_lift = self._ik.solve(
            IKTarget(np.array([*grasp[:2], self.carry_height_m]), rotation=jaws), start=q_grasp.q
        )
        q_aside = self._ik.solve(IKTarget(aside, rotation=carry), start=q_lift.q)
        q_past = self._ik.solve(IKTarget(past, rotation=carry), start=q_aside.q)
        q_over = self._ik.solve(IKTarget(over, rotation=carry), start=q_past.q)
        q_low = self._ik.solve(
            IKTarget(np.array([*goal[:2], self.release_height_m]), rotation=carry), start=q_over.q
        )
        q_away = self._ik.solve(IKTarget(over + 0.03 * UP, rotation=carry), start=q_low.q)
        pre, at = q_pre.lerobot(self.opening), q_grasp.lerobot(self.opening)
        targets = (
            pre,
            pre,
            at,
            at,
            q_grasp.lerobot(CLOSED),
            q_grasp.lerobot(CLOSED),
            q_lift.lerobot(CLOSED),
            q_aside.lerobot(CLOSED),
            q_past.lerobot(CLOSED),
            q_over.lerobot(CLOSED),
            q_over.lerobot(CLOSED),
            q_low.lerobot(CLOSED),
            q_low.lerobot(CLOSED),
            q_low.lerobot(self.opening),
            q_away.lerobot(self.opening),
            q_away.lerobot(self.opening),
        )
        self._play(obs, list(zip(targets, self.SEGMENTS, strict=True)))

    def _self_contact(self, joints: FloatArray) -> bool:
        """Whether the arm posed at `joints` (LeRobot units) touches itself."""
        model = self._env.model
        scratch = mujoco.MjData(model)
        set_arm(model, scratch, joints.tolist())
        robot = resolve(model, ROBOT)
        return any(
            int(scratch.contact[i].geom1) in robot and int(scratch.contact[i].geom2) in robot
            for i in range(scratch.ncon)
        )
