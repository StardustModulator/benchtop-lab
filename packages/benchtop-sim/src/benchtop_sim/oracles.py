# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Hand-built oracle policies for `push` and `pick_lift`: proof that every episode can be solved.

An oracle reads the simulator's true state (the cube's pose, the goal) straight from the environment, which
a learner's policy must never do, and plans with `DampedLeastSquaresIK`. Oracles exist for the task tests:
a task whose oracle fails on some seed has a broken success check or an impossible initial state. They are
not the scripted *experts* of the curriculum (those observe only what a policy observes and are built in
M3), and they are not part of EnvHub exports.

- `PickLiftOracle`: a top-down grasp, as in spike A (ADR-022): open above the cube with the jaw axis on a
  cube face normal, descend, close, lift 7 cm, hold. A min-jerk joint-space trajectory planned at reset.
- `PushOracle`: closed gripper pointing down; it moves behind the cube on the line to the goal, descends,
  then pushes, re-aiming at the goal every step from the cube's current position, and backs away once the
  cube's centre is close to the goal centre.

Examples:
    >>> from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask
    >>> env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=()))
    >>> oracle = PickLiftOracle(env)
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
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.ik import DampedLeastSquaresIK, IKOptions, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.sweep import min_jerk
from benchtop_sim.tasks.pick_lift import PICK_CUBE, PickLiftTask
from benchtop_sim.tasks.push import GOAL, PUSH_CUBE, PushTask

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv

    FloatArray = npt.NDArray[np.float64]

__all__ = ["PickLiftOracle", "PushOracle", "top_down_rotation", "yaw_of"]

_UP: Final = np.array([0.0, 0.0, 1.0])
_OPEN: Final[float] = 50.0  # gripper opening on approach (LeRobot 0-100); wide enough for a 3 cm cube
_CLOSED: Final[float] = 0.0
_LOST_M: Final[float] = (
    0.012  # the cube this far off the push line (or ahead of the fingers) needs a new push
)


def top_down_rotation(heading: float) -> FloatArray:
    """Rotation of the tool frame pointing straight down, with its jaw axis (`z`) along `heading`.

    Args:
        heading: Direction of the jaw axis in the table plane, radians from the world `+x` axis.

    Returns:
        A 3x3 rotation whose columns are the tool's `x` (approach, down), `y` and `z` (jaw) axes.
    """
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([math.cos(heading), math.sin(heading), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def yaw_of(quat: npt.ArrayLike) -> float:
    """Yaw (rotation about the world `z` axis) of a unit quaternion `(w, x, y, z)`, radians."""
    w, x, y, z = (float(v) for v in np.asarray(quat, dtype=np.float64))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _jaw_heading(cube_yaw: float, radial: float) -> float:
    """The face normal of the cube (its yaw modulo 90 degrees) closest to the radial direction."""
    quarter = math.pi / 2.0
    return cube_yaw + round((radial - cube_yaw) / quarter) * quarter


def _segments(start: FloatArray, waypoints: Sequence[tuple[FloatArray, int]]) -> FloatArray:
    rows = []
    previous = start
    for target, steps in waypoints:
        rows.append(min_jerk(previous, target, steps))
        previous = target
    return np.concatenate(rows, axis=0)


class PickLiftOracle:
    """Solves `pick_lift` from the true cube pose (see the module docstring).

    Args:
        env: An environment running `PickLiftTask`.
        grasp_height_m: Height of the tool-centre point above the table at the grasp, metres.
        lift_m: How far the tool-centre point rises after the grasp, metres.

    Raises:
        TypeError: If the environment does not run `PickLiftTask`.
    """

    # Steps per segment: to pre-grasp, settle, descend, settle, close, squeeze, lift, hold.
    SEGMENTS: Final[tuple[int, ...]] = (45, 5, 30, 8, 15, 10, 45, 60)

    def __init__(self, env: BenchtopEnv, *, grasp_height_m: float = 0.008, lift_m: float = 0.07) -> None:
        if not isinstance(env.task_def, PickLiftTask):
            raise TypeError(f"PickLiftOracle needs a PickLiftTask environment, got task {env.task!r}.")
        self._env = env
        self._ik = DampedLeastSquaresIK(so101_chain(env.model))
        self.grasp_height_m = grasp_height_m
        self.lift_m = lift_m
        self._plan: FloatArray = np.zeros((0, 6))
        self._step = 0

    def reset(self, obs: Mapping[str, object]) -> None:
        """Plan the episode's trajectory from its first observation and the cube's true pose."""
        data = self._env.data
        body = data.body(PICK_CUBE.name)
        cube, yaw = body.xpos.copy(), yaw_of(body.xquat)
        rotation = top_down_rotation(_jaw_heading(yaw, math.atan2(cube[1], cube[0])))
        grasp = np.array([cube[0], cube[1], self.grasp_height_m])
        q_grasp = self._ik.solve(IKTarget(grasp, rotation=rotation))
        q_pre = self._ik.solve(IKTarget(grasp + 0.06 * _UP, rotation=rotation), start=q_grasp.q)
        q_lift = self._ik.solve(IKTarget(grasp + self.lift_m * _UP, rotation=rotation), start=q_grasp.q)
        pre, at = q_pre.lerobot(_OPEN), q_grasp.lerobot(_OPEN)
        closed, lifted = q_grasp.lerobot(_CLOSED), q_lift.lerobot(_CLOSED)
        targets = (pre, pre, at, at, closed, closed, lifted, lifted)
        start = np.asarray(obs["agent_pos"], dtype=np.float64)
        self._plan = _segments(start, list(zip(targets, self.SEGMENTS, strict=True)))
        self._step = 0

    def act(self, obs: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The next joint target; the last one is repeated once the plan runs out."""
        del obs
        row: FloatArray = self._plan[min(self._step, len(self._plan) - 1)]
        self._step += 1
        return row.astype(np.float32)


class PushOracle:
    """Solves `push` from the true cube and goal positions (see the module docstring).

    Each attempt moves the closed gripper above a point `standoff_m` behind the cube on its line to the goal,
    descends, pushes along that line at `speed_mps` until the cube's centre is within `stop_at_m` of the goal
    (measured along the line), then lifts away. If the cube ended further than `retry_above_m` from the goal
    centre, it plans another attempt from there, at most `attempts` in all.

    Args:
        env: An environment running `PushTask`.
        push_height_m: Height of the tool-centre point above the table while pushing, metres.
        standoff_m: How far behind the cube's centre the tool descends, metres.
        speed_mps: Speed of the tool along the push, metres per second.
        stop_at_m: Stop pushing once the cube's centre is this close to the goal along the line, metres.
        retry_above_m: Push again if the cube ends further than this from the goal centre, metres.
        attempts: Most pushes per episode.

    Raises:
        TypeError: If the environment does not run `PushTask`.
    """

    def __init__(
        self,
        env: BenchtopEnv,
        *,
        push_height_m: float = 0.012,
        standoff_m: float = 0.045,
        speed_mps: float = 0.08,
        stop_at_m: float = 0.004,
        retry_above_m: float = 0.012,
        attempts: int = 4,
    ) -> None:
        if not isinstance(env.task_def, PushTask):
            raise TypeError(f"PushOracle needs a PushTask environment, got task {env.task!r}.")
        self._env = env
        self._ik = DampedLeastSquaresIK(so101_chain(env.model))
        self.push_height_m = push_height_m
        self.standoff_m = standoff_m
        self.step_m = speed_mps / env.config.fps
        self.stop_at_m = stop_at_m
        self.retry_above_m = retry_above_m
        self.attempts = attempts
        self._step_ik = DampedLeastSquaresIK(self._ik.chain, IKOptions(restarts=0))
        self._queue: list[FloatArray] = []
        self._pushing = False
        self._tool: FloatArray = np.zeros(3)
        self._q: FloatArray = np.zeros(5)
        self._direction: FloatArray = np.zeros(3)
        self._last: FloatArray = np.zeros(6)
        self._used = 0

    def reset(self, obs: Mapping[str, object]) -> None:
        """Plan the first approach from the first observation and the true positions."""
        self._used = 0
        self._pushing = False
        self._last = np.asarray(obs["agent_pos"], dtype=np.float64)
        self._plan_approach(self._last)

    def act(self, obs: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The next joint target."""
        del obs
        if self._queue:
            self._last = self._queue.pop(0)
            if not self._queue and self._used and not self._pushing and self._tool[2] <= self.push_height_m:
                self._pushing = True  # the descent is over: push from the next step
        elif self._pushing:
            self._last = self._push()
        elif self._used < self.attempts and self._error() > self.retry_above_m:
            self._plan_approach(self._last)
            self._last = self._queue.pop(0)
        return self._last.astype(np.float32)

    def _plan_approach(self, start: FloatArray) -> None:
        cube, goal = self._positions()
        direction = _toward(cube, goal)
        behind = np.array([*(cube[:2] - self.standoff_m * direction[:2]), self.push_height_m])
        rotation = _push_rotation(direction)
        q_down = self._ik.solve(IKTarget(behind, rotation=rotation))
        q_pre = self._ik.solve(IKTarget(behind + 0.06 * _UP, rotation=rotation), start=q_down.q)
        pre, down = q_pre.lerobot(_CLOSED), q_down.lerobot(_CLOSED)
        first = self._used == 0
        moves = [(pre, 35 if first else 25), (pre, 2), (down, 15), (down, 2)]
        self._queue = list(_segments(start, moves))
        self._tool, self._q, self._direction = behind, q_down.q, direction
        self._used += 1

    def _push(self) -> FloatArray:
        cube, goal = self._positions()
        offset = cube[:2] - self._tool[:2]
        remaining = float(np.dot(goal[:2] - cube[:2], self._direction[:2]))
        sideways = abs(float(self._direction[0] * offset[1] - self._direction[1] * offset[0]))
        # Stop at the goal, or when the cube slid off the line or away from the fingers: aim again.
        if (
            remaining <= self.stop_at_m
            or sideways > _LOST_M
            or float(np.hypot(*offset)) > self.standoff_m + _LOST_M
        ):
            return self._lift_away()
        self._tool = self._tool + self.step_m * self._direction
        target = IKTarget(self._tool, rotation=_push_rotation(self._direction))
        result = self._step_ik.solve(target, start=self._q)
        self._q = result.q
        return result.lerobot(_CLOSED)

    def _lift_away(self) -> FloatArray:
        self._pushing = False
        away = self._tool - 0.02 * self._direction + 0.06 * _UP
        q_away = self._ik.solve(IKTarget(away, rotation=_push_rotation(self._direction)), start=self._q)
        self._tool = away
        self._queue = list(_segments(self._last, [(q_away.lerobot(_CLOSED), 12)]))
        return self._queue.pop(0)

    def _error(self) -> float:
        cube, goal = self._positions()
        return float(np.hypot(*(goal[:2] - cube[:2])))

    def _positions(self) -> tuple[FloatArray, FloatArray]:
        data = self._env.data
        return data.body(PUSH_CUBE.name).xpos.copy(), data.body(GOAL.name).xpos.copy()


def _toward(cube: FloatArray, goal: FloatArray) -> FloatArray:
    delta = np.array([goal[0] - cube[0], goal[1] - cube[1], 0.0])
    return delta / max(float(np.linalg.norm(delta)), 1e-9)


def _push_rotation(direction: FloatArray) -> FloatArray:
    # Jaw axis across the push, so the closed fingers push with their flat side.
    return top_down_rotation(math.atan2(direction[1], direction[0]) + math.pi / 2.0)
