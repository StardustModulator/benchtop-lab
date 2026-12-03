# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`CartesianTeleop`: drive the SO-101's gripper in Cartesian space, one control step at a time.

Inputs move a **target** `ToolPose` (key presses by whole steps, a gamepad by small amounts every step). Each
control step (`act`), the **command** follows the target at a bounded speed, `JogSolver` turns it into joint
angles starting from the previous command, and the controller returns the six absolute joint targets the
environment expects (LeRobot units). So a burst of key presses becomes a smooth move, never a jump, and the
recorded actions are what the arm was really told to do.

The target stays inside `TeleopBounds` (above the table, within reach). When the arm cannot follow (a joint
limit or the edge of the workspace), it goes as far as it can, the target is pulled back to where the gripper
really is, and `status.at_limit` says so until the next input.

`CartesianTeleop` has the `reset` / `act` interface of a scripted expert (`benchtop_sim.demo.DemoController`),
so a teleoperated episode records exactly like a scripted one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from benchtop_sim.kinematics import arm_lerobot, arm_radians
from benchtop_sim.teleop.jog import JogSolver, ToolPose, tool_pose

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from benchtop_sim.geometry import FloatArray
    from benchtop_sim.kinematics import KinematicChain
    from benchtop_sim.teleop.keys import Jog

__all__ = ["STEP_LEVELS", "CartesianTeleop", "JogSteps", "TeleopBounds", "TeleopStatus", "ToolDelta"]

_MAX_JOINT_JUMP: Final = 0.35
"""Largest change of any joint in one control step, radians; a bigger one is a posture flip and is refused."""
_GRIPPER_JOINT: Final = 5
_ROLL_JOINT: Final = 4
_PITCH_SLACK: Final = math.radians(1.0)
"""Pitch error, radians, beyond which the arm counts as unable to hold the requested tilt."""
_SAME: Final = 1e-9  # metres or radians: a clamp that moved the pose less than this did not change it
_TINY: Final = 1e-9  # metres: a tip this close to the base axis has no direction


@dataclass(frozen=True, slots=True)
class ToolDelta:
    """A change of the target: metres for the tip, radians for pitch and roll, percent for the gripper."""

    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    dpitch: float = 0.0
    droll: float = 0.0
    dgripper: float = 0.0

    @property
    def is_zero(self) -> bool:
        """Whether this delta changes nothing."""
        return not any((self.dx, self.dy, self.dz, self.dpitch, self.droll, self.dgripper))


@dataclass(frozen=True, slots=True)
class JogSteps:
    """How far one key press moves the target.

    Attributes:
        position_m: Tip step, metres.
        angle_rad: Pitch and roll step, radians.
        gripper: Gripper step, percent of the opening.
    """

    position_m: float
    angle_rad: float
    gripper: float

    def delta(self, jog: Jog) -> ToolDelta:
        """The target change of one press of `jog`."""
        size = {
            "x": self.position_m,
            "y": self.position_m,
            "z": self.position_m,
            "pitch": self.angle_rad,
            "roll": self.angle_rad,
            "gripper": self.gripper,
        }[jog.axis] * jog.sign
        name = {"x": "dx", "y": "dy", "z": "dz", "pitch": "dpitch", "roll": "droll", "gripper": "dgripper"}
        return ToolDelta(**{name[jog.axis]: size})


STEP_LEVELS: Final[tuple[JogSteps, ...]] = (
    JogSteps(0.002, math.radians(2.0), 5.0),
    JogSteps(0.005, math.radians(5.0), 10.0),
    JogSteps(0.010, math.radians(10.0), 20.0),
)
"""Fine, normal (the default) and coarse key steps."""


@dataclass(frozen=True, slots=True)
class TeleopBounds:
    """Where the target may go, in the arm's base frame (the table top is `z = 0`).

    Attributes:
        z_min: Lowest tip height, metres (keeps the fingers off the table).
        z_max: Highest tip height, metres.
        reach_min: Smallest horizontal distance from the base axis, metres.
        reach_max: Largest horizontal distance from the base axis, metres (the SO-101 reaches about 0.44 m).
        pitch_min: Lowest pitch, radians (negative points the tip up).
        pitch_max: Highest pitch, radians (`pi/2` points straight down).
    """

    z_min: float = 0.005
    z_max: float = 0.40
    reach_min: float = 0.08
    reach_max: float = 0.45
    pitch_min: float = math.radians(-30.0)
    pitch_max: float = math.radians(90.0)

    def __post_init__(self) -> None:
        values = (self.z_min, self.z_max, self.reach_min, self.reach_max, self.pitch_min, self.pitch_max)
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"TeleopBounds must be finite; got {self!r}.")
        if not (
            self.z_min < self.z_max
            and 0 <= self.reach_min < self.reach_max
            and self.pitch_min < self.pitch_max
        ):
            raise ValueError(f"TeleopBounds need each minimum below its maximum; got {self!r}.")

    def clamp(self, pose: ToolPose, base: npt.ArrayLike) -> ToolPose:
        """`pose` moved to the nearest point inside the bounds (`base` is the arm base's world position)."""
        origin = np.asarray(base, dtype=np.float64)
        x, y, z = (float(v) for v in np.asarray(pose.position) - origin)
        radius = math.hypot(x, y)
        if radius > self.reach_max or radius < self.reach_min:
            scale = (self.reach_max if radius > self.reach_max else self.reach_min) / max(radius, _TINY)
            if radius < _TINY:
                x, y, scale = 1.0, 0.0, self.reach_min
            x, y = x * scale, y * scale
        z = min(max(z, self.z_min), self.z_max)
        return ToolPose(
            (x + float(origin[0]), y + float(origin[1]), z + float(origin[2])),
            min(max(pose.pitch, self.pitch_min), self.pitch_max),
            pose.roll,
        )


def _same(a: ToolPose, b: ToolPose) -> bool:
    """Whether two poses are equal up to rounding."""
    values = (*np.subtract(a.position, b.position), a.pitch - b.pitch, a.roll - b.roll)
    return all(abs(float(v)) < _SAME for v in values)


@dataclass(frozen=True, slots=True)
class TeleopStatus:
    """What the operator sees: where the gripper is going and where it is.

    Attributes:
        target: The target pose.
        command: The pose the last action solved for (it trails the target at a bounded speed).
        gripper: The gripper opening sent, percent (0 closed, 100 open).
        at_limit: Whether the arm could not follow the last input: a joint limit, a tilt the joints cannot
            hold, or the edge of the workspace (`TeleopBounds`, the roll limits).
        level: Index into `STEP_LEVELS`.
        steps: The key step at that level.
    """

    target: ToolPose
    command: ToolPose
    gripper: float
    at_limit: bool
    level: int
    steps: JogSteps


@dataclass(slots=True)
class _State:
    q: FloatArray
    command: ToolPose
    target: ToolPose
    start: ToolPose
    gripper: float
    at_limit: bool = False


class CartesianTeleop:
    """Cartesian teleoperation of the SO-101 through `JogSolver`.

    Args:
        chain: The arm, from `so101_chain(env.model)` (includes the mount pose).
        fps: Control rate, steps per second.
        bounds: Where the target may go.
        max_speed: Fastest tip speed while following the target, metres per second.
        max_turn: Fastest pitch or roll change, radians per second.
        level: Starting index into `STEP_LEVELS`.

    Examples:
        >>> import numpy as np
        >>> from benchtop_sim.kinematics import so101_chain
        >>> from benchtop_sim.so101 import HOME
        >>> from benchtop_sim.teleop.keys import Jog
        >>> teleop = CartesianTeleop(so101_chain())
        >>> teleop.reset({"agent_pos": np.array(HOME, dtype=np.float32)}, {})
        >>> start = teleop.status.command.position[2]
        >>> teleop.press(Jog("z", 1))  # one 5 mm step up (the default level)
        >>> action = teleop.act({}, {})
        >>> round(teleop.status.command.position[2] - start, 6), action.shape
        (0.005, (6,))
    """

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: int = 30,
        bounds: TeleopBounds | None = None,
        max_speed: float = 0.25,
        max_turn: float = math.radians(120.0),
        level: int = 1,
    ) -> None:
        if fps < 1:
            raise ValueError(f"CartesianTeleop: `fps` must be at least 1, got {fps}.")
        for name, value in (("max_speed", max_speed), ("max_turn", max_turn)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(
                    f"CartesianTeleop: `{name}` must be a positive finite number, got {value!r}."
                )
        if not 0 <= level < len(STEP_LEVELS):
            raise ValueError(f"CartesianTeleop: `level` must be 0 to {len(STEP_LEVELS) - 1}, got {level}.")
        self.chain = chain
        self.bounds = bounds or TeleopBounds()
        self.solver = JogSolver(chain)
        self._max_move = max_speed / fps
        self._max_turn = max_turn / fps
        self._level = level
        self._state: _State | None = None

    # ------------------------------------------------------------------ inputs

    def reset(self, obs: Mapping[str, Any], info: Mapping[str, Any]) -> None:
        """Start an episode: the target and the command become the arm's measured pose.

        Args:
            obs: The first observation; only `agent_pos` (LeRobot units) is read.
            info: Unused (part of the controller interface).
        """
        agent = np.asarray(obs["agent_pos"], dtype=np.float64)
        q = self.chain.clip(arm_radians(agent))
        pose = tool_pose(self.chain, q)
        gripper = float(np.clip(agent[_GRIPPER_JOINT], 0.0, 100.0))
        self._state = _State(q=q, command=pose, target=pose, start=pose, gripper=gripper)

    def press(self, jog: Jog) -> None:
        """Move the target by one key step of `jog` at the current level."""
        self.nudge(STEP_LEVELS[self._level].delta(jog))

    def nudge(self, delta: ToolDelta) -> None:
        """Move the target by `delta` (kept inside the bounds and the gripper's 0 to 100 range)."""
        state = self._require()
        if delta.is_zero:
            return
        moved = state.target.moved(
            dx=delta.dx, dy=delta.dy, dz=delta.dz, dpitch=delta.dpitch, droll=delta.droll
        )
        lower, upper = float(self.chain.lower[_ROLL_JOINT]), float(self.chain.upper[_ROLL_JOINT])
        kept = replace(moved, roll=min(max(moved.roll, lower), upper))
        kept = self.bounds.clamp(kept, self.chain.base_position)
        state.target = kept
        state.gripper = min(max(state.gripper + delta.dgripper, 0.0), 100.0)
        # A move that the bounds or the roll limits cut short is at the edge of the workspace.
        state.at_limit = not _same(kept, moved)

    def home(self) -> None:
        """Send the target back to the pose the episode started in."""
        state = self._require()
        state.target = state.start
        state.at_limit = False

    def finer(self) -> None:
        """Use smaller key steps (no change at the finest level)."""
        self._level = max(self._level - 1, 0)

    def coarser(self) -> None:
        """Use larger key steps (no change at the coarsest level)."""
        self._level = min(self._level + 1, len(STEP_LEVELS) - 1)

    # ------------------------------------------------------------------ control

    def act(self, obs: Mapping[str, Any], info: Mapping[str, Any]) -> npt.NDArray[np.float32]:
        """The six joint targets (LeRobot units) for this step: the command moves one bounded step.

        Args:
            obs: Unused: the controller follows its own command, so a lagging arm does not make it drift.
            info: Unused.

        Raises:
            RuntimeError: If `reset` was not called first.
        """
        state = self._require()
        step = self._toward(state.command, state.target)
        if step != state.command:
            result = self.solver.solve(step, state.q)
            jump = float(np.max(np.abs(np.asarray(result.q) - state.q)))
            if result.reached and jump <= _MAX_JOINT_JUMP:
                state.q, state.command = np.array(result.q), step
                if abs(result.pitch_error) > _PITCH_SLACK:
                    # The tip got there but the joints could not hold the tilt: show the real pitch, and stop
                    # the target from winding further than the arm can follow.
                    reached = step.pitch - result.pitch_error
                    state.command = replace(step, pitch=reached)
                    state.target = replace(state.target, pitch=reached)
                    state.at_limit = True
            else:
                self._stop_at_limit(state, np.asarray(result.q), jump)
        return arm_lerobot(state.q, state.gripper).astype(np.float32)

    @property
    def status(self) -> TeleopStatus:
        """The target, the command and whether the arm is at a limit.

        Raises:
            RuntimeError: If `reset` was not called first.
        """
        state = self._require()
        return TeleopStatus(
            target=state.target,
            command=state.command,
            gripper=state.gripper,
            at_limit=state.at_limit,
            level=self._level,
            steps=STEP_LEVELS[self._level],
        )

    def _stop_at_limit(self, state: _State, q: FloatArray, jump: float) -> None:
        """Keep the part of the move the arm managed, then stop the target where the gripper really is."""
        if jump <= _MAX_JOINT_JUMP:
            reached = tool_pose(self.chain, q)
            before = np.linalg.norm(np.subtract(state.target.position, state.command.position))
            after = np.linalg.norm(np.subtract(state.target.position, reached.position))
            if after < before:
                state.q = np.array(q)
                state.command = replace(state.command, position=reached.position, roll=reached.roll)
        state.target = state.command
        state.at_limit = True

    def _toward(self, command: ToolPose, target: ToolPose) -> ToolPose:
        """One bounded step of the command toward the target (tip, pitch and roll each speed-limited)."""
        offset = np.subtract(target.position, command.position)
        distance = float(np.linalg.norm(offset))
        if distance > self._max_move:
            offset *= self._max_move / distance
        x, y, z = (float(v) for v in np.add(command.position, offset))
        turn = self._max_turn
        pitch = command.pitch + min(max(target.pitch - command.pitch, -turn), turn)
        roll = command.roll + min(max(target.roll - command.roll, -turn), turn)
        return ToolPose((x, y, z), pitch, roll)

    def _require(self) -> _State:
        if self._state is None:
            raise RuntimeError("CartesianTeleop: call reset() with the first observation before using it.")
        return self._state
