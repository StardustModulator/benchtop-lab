# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
r"""Jogging the gripper in Cartesian space: a small, warm-started inverse-kinematics step for teleoperation.

A person driving the arm thinks in three things: where the gripper tip is, how steeply it points down, and how
its jaws are turned. A `ToolPose` holds exactly that:

* `position`: the tool-centre point (`gripperframe`), metres, world frame (`x` forward from the robot base,
  `y` to the robot's left, `z` up from the table top);
* `pitch`: the angle of the approach axis below the horizontal, radians (`0` points straight out,
  $\pi/2$ straight down);
* `roll`: the `wrist_roll` joint angle, radians, set directly because it turns the jaws about the approach
  axis without moving the tip much.

`JogSolver` turns a `ToolPose` into the four other arm joints with a prioritised damped-least-squares
iteration: the position comes first (three equations on `shoulder_pan`, `shoulder_lift`, `elbow_flex`,
`wrist_flex`), and the pitch is tracked in what is left (the one-dimensional null space of the position task).
So when the requested pitch is out of reach (for instance pointing straight down far from the base, where
`wrist_flex` sits at its limit), the tip still goes exactly where it was asked and the pitch comes as close as
the joint limits allow. Each solve starts from the previous configuration and never restarts from random
configurations: a teleoperated arm must move a little each step, never jump to another arm posture.

Examples:
    >>> import numpy as np
    >>> from benchtop_sim.kinematics import arm_radians, so101_chain
    >>> from benchtop_sim.so101 import HOME
    >>> chain = so101_chain()
    >>> q = arm_radians(np.array(HOME))
    >>> start = tool_pose(chain, q)
    >>> moved = start.moved(dx=0.02)
    >>> result = JogSolver(chain).solve(moved, q)
    >>> result.reached, bool(result.position_error < 1e-3)
    (True, True)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.geometry import readonly
from benchtop_sim.kinematics import APPROACH_AXIS

if TYPE_CHECKING:
    import numpy.typing as npt

    from benchtop_sim.geometry import FloatArray
    from benchtop_sim.kinematics import KinematicChain

__all__ = ["JogResult", "JogSolver", "ToolPose", "pitch_of", "tool_pose"]

_POSITIONED: Final = 3  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex: the joints the solver moves
_ROLL: Final = 4  # wrist_roll, set directly from the pose
_APPROACH: Final = np.asarray(APPROACH_AXIS, dtype=np.float64)
_LIMIT_EPS: Final = 1e-9
_PITCH_DONE: Final = 1e-4  # radians: the pitch counts as met
_NO_STEP: Final = 1e-12  # radians: a step this small changes nothing
_NULL_DAMPING: Final = 1e-2
"""Damping of the pitch task: fades it out where the position task leaves (almost) no freedom."""


def pitch_of(rotation: npt.ArrayLike) -> float:
    """The angle of the tool's approach axis below the horizontal, radians (`pi/2` = pointing straight down).

    Args:
        rotation: The tool frame's rotation matrix in the world frame, shape `(3, 3)`.
    """
    axis = np.asarray(rotation, dtype=np.float64) @ _APPROACH
    return math.asin(float(np.clip(-axis[2], -1.0, 1.0)))


@dataclass(frozen=True, slots=True)
class ToolPose:
    """Where the gripper should be: tip position, approach pitch and wrist roll.

    Attributes:
        position: Tool-centre point `(x, y, z)`, metres, world frame.
        pitch: Approach-axis angle below the horizontal, radians.
        roll: `wrist_roll` joint angle, radians.
    """

    position: tuple[float, float, float]
    pitch: float
    roll: float

    def moved(
        self, *, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, dpitch: float = 0.0, droll: float = 0.0
    ) -> ToolPose:
        """This pose shifted by the given amounts (metres and radians)."""
        x, y, z = self.position
        return ToolPose((x + dx, y + dy, z + dz), self.pitch + dpitch, self.roll + droll)

    def with_position(self, position: npt.ArrayLike) -> ToolPose:
        """This pose with another tip position."""
        x, y, z = (float(v) for v in np.asarray(position, dtype=np.float64).reshape(3))
        return replace(self, position=(x, y, z))


def tool_pose(chain: KinematicChain, q: npt.ArrayLike) -> ToolPose:
    """The `ToolPose` of an arm configuration (five joint angles, radians)."""
    pose = chain.fk(q)
    x, y, z = (float(v) for v in pose.position)
    return ToolPose((x, y, z), pitch_of(pose.rotation), float(np.asarray(q, dtype=np.float64)[_ROLL]))


@dataclass(frozen=True, slots=True, eq=False)
class JogResult:
    """The outcome of one `JogSolver.solve`.

    Attributes:
        q: The five arm joint angles, radians, inside the joint limits (read-only).
        position_error: Distance from the reached tip to the requested one, metres.
        pitch_error: Requested minus reached pitch, radians (non-zero when the limits forbid the pitch).
        reached: Whether the tip is within the solver's position tolerance.
    """

    q: FloatArray
    position_error: float
    pitch_error: float
    reached: bool


class JogSolver:
    """Solves a `ToolPose` from a nearby configuration: position first, pitch as close as the limits allow.

    Args:
        chain: The arm, usually `so101_chain(env.model)`.
        position_tolerance: The tip counts as reached within this distance, metres.
        iterations: Most iterations per solve; a jog of a few millimetres converges in two or three.
        damping: Damping of the position task, metres; keeps steps finite near a stretched-out arm.
        max_step: Largest change of any joint per iteration, radians.
    """

    def __init__(
        self,
        chain: KinematicChain,
        *,
        position_tolerance: float = 1e-3,
        iterations: int = 30,
        damping: float = 1e-2,
        max_step: float = 0.2,
    ) -> None:
        for name, value in (
            ("position_tolerance", position_tolerance),
            ("damping", damping),
            ("max_step", max_step),
        ):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"JogSolver: `{name}` must be a positive finite number, got {value!r}.")
        if iterations < 1:
            raise ValueError(f"JogSolver: `iterations` must be at least 1, got {iterations}.")
        if chain.dof != _ROLL + 1:
            raise ValueError(f"JogSolver needs the five SO-101 arm joints; this chain has {chain.dof}.")
        self.chain = chain
        self.position_tolerance = float(position_tolerance)
        self.iterations = int(iterations)
        self.damping = float(damping)
        self.max_step = float(max_step)

    def solve(self, target: ToolPose, start: npt.ArrayLike) -> JogResult:
        """The configuration closest to `start` that puts the tip at `target.position`.

        Args:
            target: The requested pose. Its roll is clipped to the `wrist_roll` limits.
            start: The configuration to start from (the arm's last command), radians, shape `(5,)`.

        Returns:
            The solution, always inside the joint limits; check `reached` before using it.

        Raises:
            ValueError: If `start` is not five finite angles or the target is not finite.
        """
        q = self.chain.clip(start)
        goal = np.asarray(target.position, dtype=np.float64)
        if not (np.all(np.isfinite(goal)) and math.isfinite(target.pitch) and math.isfinite(target.roll)):
            raise ValueError(f"A jog target must be finite; got {target!r}.")
        q[_ROLL] = float(np.clip(target.roll, self.chain.lower[_ROLL], self.chain.upper[_ROLL]))
        result = self._iterate(goal, target.pitch, q.copy(), track_pitch=True)
        if not result.reached:
            # The pitch held the tip back (e.g. `elbow_flex` folded to its limit): the position wins.
            result = self._iterate(goal, target.pitch, q, track_pitch=False)
        return result

    def _iterate(self, goal: FloatArray, pitch: float, q: FloatArray, *, track_pitch: bool) -> JogResult:
        for _ in range(self.iterations):
            position, rotation, jac = self.chain.pose_and_jacobian(q)
            error = goal - position
            pitch_error = pitch - pitch_of(rotation) if track_pitch else 0.0
            if float(np.linalg.norm(error)) < self.position_tolerance / 10 and abs(pitch_error) < _PITCH_DONE:
                break
            step = self._step(q, error, pitch_error, rotation, jac, track_pitch=track_pitch)
            largest = float(np.max(np.abs(step)))
            if largest < _NO_STEP:
                break
            if largest > self.max_step:
                step *= self.max_step / largest
            q[: _POSITIONED + 1] = np.clip(
                q[: _POSITIONED + 1] + step,
                self.chain.lower[: _POSITIONED + 1],
                self.chain.upper[: _POSITIONED + 1],
            )
        position, rotation = self.chain.site_pose(q)
        position_error = float(np.linalg.norm(goal - position))
        return JogResult(
            q=readonly(q),
            position_error=position_error,
            pitch_error=float(pitch - pitch_of(rotation)),
            reached=position_error <= self.position_tolerance,
        )

    def _step(
        self,
        q: FloatArray,
        error: FloatArray,
        pitch_error: float,
        rotation: FloatArray,
        jac: FloatArray,
        *,
        track_pitch: bool,
    ) -> FloatArray:
        """One prioritised step on the four positioning joints; joints pinned at a limit sit out."""
        moving = slice(0, _POSITIONED + 1)
        j_pos = jac[:3, moving]
        axis = rotation @ _APPROACH
        # d(axis)/dq_j = omega_j x axis; pitch = asin(-axis_z), so d(pitch) = -d(axis_z) / cos(pitch).
        d_axis_z = np.cross(jac[3:, moving].T, axis)[:, 2]
        j_pitch = -d_axis_z / max(math.sqrt(max(1.0 - axis[2] ** 2, 0.0)), 1e-6)
        if not track_pitch:
            j_pitch = np.zeros_like(j_pitch)
        free = np.ones(_POSITIONED + 1, dtype=bool)
        step: FloatArray = np.zeros(_POSITIONED + 1)
        for _ in range(2):  # a second pass without the joints the first pass pushed past a limit
            step = _prioritised(j_pos * free, error, j_pitch * free, pitch_error, self.damping)
            at_lower = (q[moving] <= self.chain.lower[moving] + _LIMIT_EPS) & (step < 0)
            at_upper = (q[moving] >= self.chain.upper[moving] - _LIMIT_EPS) & (step > 0)
            pinned = at_lower | at_upper
            if not np.any(pinned & free):
                break
            free &= ~pinned
        return np.asarray(step * free, dtype=np.float64)


def _prioritised(
    j_pos: FloatArray, error: FloatArray, j_pitch: FloatArray, pitch_error: float, damping: float
) -> FloatArray:
    """Damped least squares for the position, then the pitch inside the position task's null space."""
    gram = j_pos @ j_pos.T + damping**2 * np.eye(3)
    j_pos_pinv = j_pos.T @ np.linalg.solve(gram, np.eye(3))
    step = j_pos_pinv @ error
    null = np.eye(j_pos.shape[1]) - j_pos_pinv @ j_pos
    projected = j_pitch @ null
    norm2 = float(projected @ projected)
    step = step + projected * ((pitch_error - float(j_pitch @ step)) / (norm2 + _NULL_DAMPING))
    return np.asarray(step, dtype=np.float64)
