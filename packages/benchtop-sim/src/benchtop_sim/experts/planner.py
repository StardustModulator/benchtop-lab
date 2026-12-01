# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Cartesian waypoint planner: smooth moves between tool poses, tracked by inverse kinematics.

A waypoint is a tool-centre position, an optional orientation and a gripper opening. Two interpolations:

* **joint** solves inverse kinematics at the waypoint (starting from the previous configuration, so the
  arm takes the nearest solution) and minimum-jerk interpolates the joints and the gripper. Use it for a
  free-space move, where only the ends of the motion matter. The profile has zero velocity at both ends.
* **cartesian** minimum-jerks (or, for a push, linearly interpolates) the tool position along the straight
  line, slerps the orientation, and solves inverse kinematics at every control step from the previous
  one. The tool stays on that line. Use it when the path itself matters, such as pushing a cube.

Every solve is deterministic: restarts use `IKOptions.seed`, never a global generator.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.experts.errors import PlanError
from benchtop_sim.experts.gripper import Timing, blend_opening, check_opening, measured_opening, sample_blends
from benchtop_sim.geometry import Pose, rotation_log
from benchtop_sim.ik import AxisAlignment, DampedLeastSquaresIK, IKOptions, IKResult, IKTarget
from benchtop_sim.kinematics import KinematicChain, arm_lerobot, arm_radians
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.sweep import min_jerk

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["CartesianPlanner", "SegmentPlayback", "Trajectory"]

FloatArray = npt.NDArray[np.float64]
_JUMP_RAD: Final[float] = 0.5
"""A tracking step that moves a joint more than this has left the local solution."""
_TINY_ROTATION: Final[float] = 1e-12
_TRACK_ORIENTATION_RAD: Final[float] = 0.05
"""A tracking step this close in orientation is accepted when its position is already on the line."""
_USABLE_POSITION_M: Final[float] = 0.02
"""A waypoint solve whose tool is at most this far from the request is usable.

The solver's own convergence test is 0.1 mm. On this arm a straight-down wrist at the edge of the bench
stops short of that, by up to a couple of centimetres, and that nearest configuration is the one the task
oracles execute. Two centimetres is still inside a grasp or a push; a point outside the workspace is
metres away and is still rejected.
"""
_USABLE_ORIENTATION_RAD: Final[float] = math.radians(20.0)
"""A waypoint solve whose wrist is at most this far from the request is usable (see `_USABLE_POSITION_M`)."""


def _position(value: npt.ArrayLike, *, what: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{what} must be 3 finite coordinates in metres; got shape {array.shape}.")
    return array


def _rotation(value: npt.ArrayLike) -> FloatArray:
    """Return a copy of a validated 3×3 rotation matrix."""
    return np.array(Pose(np.zeros(3), value).rotation, dtype=np.float64, copy=True)


def _usable(result: IKResult) -> bool:
    """Whether the nearest configuration is close enough to execute as this waypoint."""
    return result.position_error <= _USABLE_POSITION_M and result.orientation_error <= _USABLE_ORIENTATION_RAD


def _steps(steps: int) -> int:
    # `steps` is typed as int, but bool is an int at runtime and must not count as one step.
    count: object = steps
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"A trajectory segment needs at least 1 step, got {steps!r}.")
    return count


def _apply_rotation(rotation: FloatArray, rotvec: FloatArray) -> FloatArray:
    angle = float(np.linalg.norm(rotvec))
    if angle < _TINY_ROTATION:
        return np.array(rotation, dtype=np.float64, copy=True)
    axis = rotvec / angle
    x, y, z = (float(part) for part in axis)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    delta = np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)
    return delta @ rotation


def _slerp(start: FloatArray, end: FloatArray, blends: FloatArray) -> FloatArray:
    """Orientations along the shortest path from `start` to `end`. The last sample is exactly `end`."""
    rotvec = rotation_log(end @ start.T)
    out = np.empty((blends.shape[0], 3, 3), dtype=np.float64)
    for index, blend in enumerate(blends):
        out[index] = _apply_rotation(start, rotvec * float(blend))
    out[-1] = end
    return out


class Trajectory:
    """A sequence of joint actions, with the tool position each action was planned toward.

    `pop` walks the sequence once and then repeats the last action, so a caller can keep stepping
    after the move has finished.

    Args:
        actions: Shape `(steps, 6)`, LeRobot units.
        positions: Shape `(steps, 3)`, the planned tool position of each action, metres. `None` if the
            trajectory does not carry one (a hold can omit it).
    """

    def __init__(self, actions: npt.ArrayLike, positions: npt.ArrayLike | None = None) -> None:
        array = np.asarray(actions, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != NUM_JOINTS or array.shape[0] < 1:  # noqa: PLR2004
            raise ValueError(f"A trajectory needs actions of shape (steps, {NUM_JOINTS}), got {array.shape}.")
        if not np.all(np.isfinite(array)):
            raise ValueError("A trajectory's actions must be finite.")
        self.actions: FloatArray = array
        self.positions: FloatArray | None
        if positions is None:
            self.positions = None
        else:
            points = np.asarray(positions, dtype=np.float64)
            if points.shape != (array.shape[0], 3) or not np.all(np.isfinite(points)):
                raise ValueError(
                    f"Tool positions must have shape ({array.shape[0]}, 3) and be finite; got {points.shape}."
                )
            self.positions = points
        self._index: int = 0

    def __len__(self) -> int:
        """The number of planned steps, not counting the hold after the end."""
        return int(self.actions.shape[0])

    @property
    def done(self) -> bool:
        """Whether `pop` has already returned every planned step."""
        return self._index >= len(self)

    def pop(self) -> FloatArray:
        """The next action (a copy). After the last step, the last action repeats."""
        index = min(self._index, len(self) - 1)
        self._index += 1
        return np.array(self.actions[index], dtype=np.float64, copy=True)

    def last_position(self) -> FloatArray:
        """The planned tool position of the action most recently returned by `pop` (a copy).

        Raises:
            RuntimeError: If `pop` has not been called, or this trajectory has no tool positions.
        """
        if self._index == 0:
            raise RuntimeError("No step of this trajectory has been taken yet.")
        if self.positions is None:
            raise RuntimeError("This trajectory has no planned tool positions.")
        row = self.positions[min(self._index, len(self)) - 1]
        return np.array(row, dtype=np.float64, copy=True)

    @classmethod
    def hold(cls, action: npt.ArrayLike, steps: int, *, position: npt.ArrayLike | None = None) -> Trajectory:
        """Repeat one action for `steps` steps, optionally with a fixed tool position.

        Args:
            action: Shape `(6,)`, LeRobot units.
            steps: How many times to repeat it, at least 1.
            position: Tool position to report for every step, metres.

        Returns:
            A trajectory of identical actions.
        """
        row = np.asarray(action, dtype=np.float64)
        count = _steps(steps)
        held = None if position is None else _position(position, what="A hold position")
        points = None if held is None else np.tile(held, (count, 1))
        return cls(np.tile(row, (count, 1)), points)


class SegmentPlayback:
    """Play named trajectory segments in order.

    The phase of a step is the segment the action belongs to. When a segment is exhausted the next `pop`
    moves to the following segment before taking its action, so the phase and the action agree.

    Args:
        segments: `(phase name, trajectory)` pairs, in order. At least one, each with at least one step.

    Raises:
        ValueError: If there are no segments, a phase name is empty, or a trajectory is empty.
    """

    def __init__(self, segments: Sequence[tuple[str, Trajectory]]) -> None:
        if not segments:
            raise ValueError("A playback needs at least one segment.")
        self._phases = tuple(phase for phase, _ in segments)
        self._trajs = tuple(traj for _, traj in segments)
        for phase, traj in segments:
            if not phase:
                raise ValueError(f"A segment phase must be a non-empty string, got {phase!r}.")
            if len(traj) < 1:
                raise ValueError(f"Segment {phase!r} has no steps.")
        self._index: int = 0

    @property
    def phase(self) -> str:
        """Phase of the next `pop`, or of the last action once the playback is finished."""
        return self._phases[self._index]

    @property
    def finished(self) -> bool:
        """Whether every segment has been consumed."""
        return self._index == len(self._trajs) - 1 and self._trajs[-1].done

    def pop(self) -> FloatArray:
        """The next action. After the playback is finished, the last action repeats."""
        if self._trajs[self._index].done and self._index + 1 < len(self._trajs):
            self._index += 1
        return self._trajs[self._index].pop()


class CartesianPlanner:
    """Plans joint trajectories through Cartesian tool poses.

    Args:
        chain: The arm, usually `so101_chain(env.model)` so the mount pose is included.
        options: Inverse-kinematics settings. Restarts are seeded, so a plan is a pure function of its
            waypoints and these options.
        track_tolerance_m: A tracking step along a Cartesian path is accepted when the tool is at most this
            far from the sample, metres. The waypoint solver (`solve`) stays on the strict IK tolerance.

    Examples:
        >>> from benchtop_sim.kinematics import so101_chain
        >>> CartesianPlanner(so101_chain()).solve((0.22, 0.0, 0.06)).converged
        True
    """

    def __init__(
        self,
        chain: KinematicChain,
        options: IKOptions | None = None,
        *,
        track_tolerance_m: float = 2e-3,
    ) -> None:
        if not (math.isfinite(track_tolerance_m) and track_tolerance_m > 0):
            raise ValueError(
                f"CartesianPlanner: `track_tolerance_m` must be a positive finite distance, "
                f"got {track_tolerance_m!r}."
            )
        self.chain = chain
        self.options = options or IKOptions()
        self.track_tolerance_m = float(track_tolerance_m)
        self._ik = DampedLeastSquaresIK(chain, self.options)
        self._track = DampedLeastSquaresIK(
            chain,
            IKOptions(
                max_iterations=40,
                position_tolerance=self.options.position_tolerance,
                orientation_tolerance=self.options.orientation_tolerance,
                orientation_weight=self.options.orientation_weight,
                damping=self.options.damping,
                max_step=self.options.max_step,
                restarts=0,
                seed=self.options.seed,
            ),
        )

    def solve(
        self,
        position: npt.ArrayLike,
        *,
        rotation: npt.ArrayLike | None = None,
        align: AxisAlignment | None = None,
        start_q: npt.ArrayLike | None = None,
    ) -> IKResult:
        """Solve one Cartesian waypoint.

        Args:
            position: Tool-centre point, metres.
            rotation: Full tool rotation. Mutually exclusive with `align`.
            align: An axis to point in a world direction, leaving the roll free.
            start_q: Arm configuration to start from, radians. `None` starts from the middle of the limits,
                which is how a top-down grasp finds its validated solution.

        Returns:
            The solution. A configuration within 2 cm and 20° of the waypoint is returned even when the
            solver's tighter convergence test is not met: that is the configuration a scripted expert
            executes, the same way the task oracles use the nearest solution.

        Raises:
            PlanError: If the nearest configuration is further than 2 cm or 20° from the waypoint.
            ValueError: If the position or the orientation is malformed, or both `rotation` and `align`
                are given.
        """
        target = self._target(position, rotation, align)
        result = self._ik.solve(target, start=start_q)
        if not _usable(result):
            raise PlanError(
                target.position,
                position_error_m=result.position_error,
                orientation_error_rad=result.orientation_error,
            )
        return result

    def interpolate_joints(
        self,
        start: npt.ArrayLike,
        end_q: npt.ArrayLike,
        *,
        gripper: float,
        steps: int,
        timing: Timing = "min_jerk",
    ) -> Trajectory:
        """Smooth interpolation in joint space to an already solved configuration.

        Args:
            start: Current action or `agent_pos`, shape `(6,)`, LeRobot units. The move leaves this pose.
            end_q: Arm configuration at the end of the segment, radians, shape `(5,)`.
            gripper: Gripper opening at the end of the segment, 0 to 100.
            steps: Samples in the segment, at least 1. The last sample is exactly the goal.
            timing: `min_jerk` (default) or `linear`, shared by the joints and the gripper.

        Returns:
            The segment. Its tool positions are the forward kinematics of the interpolated joints.

        Raises:
            ValueError: If a shape, the opening or `steps` is wrong.
        """
        start_q = arm_radians(self._action(start))
        goal = np.asarray(end_q, dtype=np.float64)
        if goal.shape != (self.chain.dof,) or not np.all(np.isfinite(goal)):
            raise ValueError(
                f"`end_q` must be {self.chain.dof} finite arm angles in radians; got shape {goal.shape}."
            )
        opening = check_opening(gripper, what="The target gripper opening")
        count = _steps(steps)
        if timing == "min_jerk":
            joints = min_jerk(start_q, goal, count)
        else:
            blends = sample_blends(count, timing)
            joints = start_q + blends[:, None] * (goal - start_q)
        openings = blend_opening(measured_opening(start), opening, count, timing=timing)
        positions, _ = self.chain.fk_batch(joints)
        # `arm_lerobot` is the only radians-to-degrees path (units.py), including if that mapping changes.
        rows = [arm_lerobot(joints[index], float(openings[index])) for index in range(count)]
        return Trajectory(np.stack(rows), positions)

    def interpolate_cartesian(
        self,
        start: npt.ArrayLike,
        position: npt.ArrayLike,
        *,
        steps: int,
        gripper: float,
        rotation: npt.ArrayLike | None = None,
        align: AxisAlignment | None = None,
        timing: Timing = "min_jerk",
    ) -> Trajectory:
        """Interpolate in a straight line in Cartesian space, solving IK at every step.

        The line runs from the tool position of `start` to `position`. Orientation slerps from the current
        tool frame to `rotation`, or keeps `align` for the whole segment. Position-only targets leave the
        orientation free. `min_jerk` eases out of the start and into the end; `linear` holds a constant
        speed so a push does not lose contact.

        Args:
            start: Current action or `agent_pos`, shape `(6,)`.
            position: Tool position at the end of the segment, metres.
            steps: Samples, at least 1.
            gripper: Gripper opening at the end of the segment.
            rotation: Tool rotation at the end. Mutually exclusive with `align`.
            align: Axis alignment held for the whole segment.
            timing: `min_jerk` or `linear`.

        Returns:
            The segment. Tool positions are the Cartesian samples, which the actions track.

        Raises:
            PlanError: If a sample stays further than `track_tolerance_m` from the line, or the arm would
                have to jump to a different configuration to stay on it.
            ValueError: If an argument is malformed.
        """
        action = self._action(start)
        config = arm_radians(action)
        origin, current_rotation = self.chain.site_pose(config)
        goal = _position(position, what="The end of a Cartesian segment")
        opening = check_opening(gripper, what="The target gripper opening")
        count = _steps(steps)
        blends = sample_blends(count, timing)
        positions = origin + blends[:, None] * (goal - origin)
        openings = blend_opening(measured_opening(action), opening, count, timing=timing)
        rotations = None if rotation is None else _slerp(current_rotation, _rotation(rotation), blends)
        rows: list[FloatArray] = []
        for index in range(count):
            target = IKTarget(
                positions[index],
                rotation=None if rotations is None else rotations[index],
                align=align,
            )
            config = self._track_solve(target, config)
            rows.append(arm_lerobot(config, float(openings[index])))
        return Trajectory(np.stack(rows), positions)

    def _action(self, start: npt.ArrayLike) -> FloatArray:
        action = np.asarray(start, dtype=np.float64)
        if action.shape != (NUM_JOINTS,) or not np.all(np.isfinite(action)):
            raise ValueError(
                f"The starting action must be {NUM_JOINTS} finite joint values; got shape {action.shape}."
            )
        return action

    def _target(
        self,
        position: npt.ArrayLike,
        rotation: npt.ArrayLike | None,
        align: AxisAlignment | None,
    ) -> IKTarget:
        if rotation is not None and align is not None:
            raise ValueError("A waypoint takes either a full rotation or an axis alignment, not both.")
        point = _position(position, what="A waypoint position")
        if rotation is None:
            return IKTarget(point, align=align)
        return IKTarget(point, rotation=_rotation(rotation))

    def _acceptable(self, result: IKResult) -> bool:
        return result.position_error <= self.track_tolerance_m and (
            result.converged or result.orientation_error <= _TRACK_ORIENTATION_RAD
        )

    def local_step(
        self,
        start: npt.ArrayLike,
        position: npt.ArrayLike,
        *,
        gripper: float,
        rotation: npt.ArrayLike | None = None,
        align: AxisAlignment | None = None,
    ) -> FloatArray:
        """One control step toward a pose, solved from the current joints with no restarts.

        This is the closed-loop push step. The solver starts at `start` and does not try other postures,
        so the wrist cannot flip mid-stroke. The returned configuration is executed even when the tool
        stops short of the sample: on this arm that residual is a few centimetres at the edge of the
        bench, and abandoning the stroke there lets go of the cube. `interpolate_cartesian` is the strict
        version, for a path that must stay on its line.

        Args:
            start: Current action or `agent_pos`, shape `(6,)`.
            position: Tool position to aim at, metres.
            gripper: Gripper opening of the returned action, 0 to 100.
            rotation: Tool rotation to aim at. Mutually exclusive with `align`.
            align: Axis alignment to aim at.

        Returns:
            The action, shape `(6,)`, LeRobot units.

        Raises:
            ValueError: If an argument is malformed.
        """
        action = self._action(start)
        opening = check_opening(gripper, what="The target gripper opening")
        target = self._target(position, rotation, align)
        result = self._track.solve(target, start=arm_radians(action))
        return arm_lerobot(result.q, opening)

    def _track_solve(self, target: IKTarget, q: FloatArray) -> FloatArray:
        local = self._track.solve(target, start=q)
        if self._acceptable(local):
            return local.q
        full = self._ik.solve(target, start=q)
        jumped = float(np.max(np.abs(full.q - q))) > _JUMP_RAD
        if self._acceptable(full) and not jumped:
            return full.q
        best = full if full.position_error <= local.position_error else local
        raise PlanError(
            target.position,
            position_error_m=best.position_error,
            orientation_error_rad=best.orientation_error,
        )
