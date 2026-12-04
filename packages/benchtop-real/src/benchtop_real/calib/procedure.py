# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The calibration check, step by step (PLAN §9, "Relative" part).

Both arms are read in each reference pose while they are physically in the same pose; the follower's reading
minus the leader's is the joint's calibration offset. Comparing readings while the follower *tracks* the
leader would show nothing: a servo settles where its own reading equals the command, so a miscalibrated pair
reads the same numbers in two different physical poses (ADR-026). The person therefore makes the poses match:

- **passive** (default, read-only): the person moves both arms by hand into each pose, side by side;
- **active** (`--allow-motion`, after the safety checklist): the follower drives itself slowly into each pose
  and the person moves the leader to match it, which is easier and more repeatable. At the end the follower
  drives back to where it started, the person supports it, and only then is its torque turned off.

A pose is read `samples` times at `fps`; if either arm moved during the reading, the person is asked again.
Everything that talks to a person goes through an `Operator`, so the procedure runs unchanged in the terminal,
in a rehearsal and in tests.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol

from benchtop_core.compat import calibrate_command
from benchtop_core.errors import BenchtopError
from benchtop_real import __version__
from benchtop_real.calib import analysis
from benchtop_real.calib.models import ArmRecord, CalibCheckReport, Mode, PoseCapture, Thresholds, now
from benchtop_real.calib.poses import REFERENCE_POSES, ReferencePose, ramp
from benchtop_sim.so101 import JOINTS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from benchtop_core.compat import SO101Arm

__all__ = [
    "SAFETY_CHECKLIST",
    "CheckSettings",
    "CheckStoppedError",
    "MotionStoppedError",
    "Operator",
    "PoseStep",
    "run_calib_check",
]

SAFETY_CHECKLIST: Final[tuple[str, ...]] = (
    "The follower is clamped to the table and nothing (cables, cameras, objects, hands) is within its reach.",
    "You can reach the follower's power plug: unplugging it is the emergency stop.",
    "You will keep your fingers away from the joints and the gripper while it moves (pinch points).",
    "The follower rests folded down on its rest now; it will drive back here at the end and then go limp.",
    "You have read the follower's calibration report from the passive check, or accept that a badly "
    "calibrated follower may move further than expected.",
)
"""Shown before any motion; the person must confirm all of it (PLAN §9, ARCHITECTURE §8)."""


MAX_STEP: Final = 1.0
"""Largest change of any joint between two commands in the active check (degrees or points): `speed / fps`."""
FOLDED_LIFT_MAX: Final = -60.0
"""Largest shoulder_lift (degrees) of a folded start. The active check moves the follower only from its folded
rest: from every collision-free folded start in the simulated SO-101 the first pose is reached clear of the
table."""
FOLDED_ELBOW_MIN: Final = 60.0
"""Smallest elbow_flex (degrees) of a folded start (see `FOLDED_LIFT_MAX`)."""


class CheckStoppedError(BenchtopError):
    """The person stopped the check, or a pose never stayed still enough to read."""


class MotionStoppedError(BenchtopError):
    """The follower did not reach where it was sent (blocked, or far off calibration); motion stopped."""


@dataclass(frozen=True, slots=True)
class PoseStep:
    """What the person is asked to do for one pose.

    Attributes:
        index: Position of the pose, from 1.
        total: Number of poses.
        pose: The reference pose.
        mode: `passive` (pose both arms) or `active` (match the leader to the follower).
        attempt: 1 the first time, more when the arms moved during the previous reading.
        problem: Why the pose is asked again, or `None`.
    """

    index: int
    total: int
    pose: ReferencePose
    mode: Mode
    attempt: int = 1
    problem: str | None = None


class Operator(Protocol):
    """The person running the check (the terminal, a rehearsal or a test script)."""

    def checklist(self, items: Sequence[str]) -> bool:
        """Show the safety checklist before any motion; `True` when the person confirms all of it."""
        ...

    def pose(self, step: PoseStep) -> bool:
        """Ask for a pose; `True` once the arms are in it and still, `False` to stop the check."""
        ...

    def support_arm(self) -> None:
        """Ask the person to support the follower before its torque goes off; returns when they do."""
        ...


@dataclass(frozen=True, slots=True)
class CheckSettings:
    """How the check reads the arms.

    Attributes:
        thresholds: Pass/fail thresholds.
        poses: The reference poses, in order.
        samples: Readings per arm and pose (averaged).
        fps: Reading and command rate, per second.
        still: Largest change of any joint during a reading (degrees or points) for the arms to count as
            still.
        max_attempts: Readings of one pose before the check stops.
        speed: Active mode: the follower's top joint speed, degrees (or points) per second.
        settle_seconds: Active mode: wait after reaching a pose before reading.
        stall: Active mode: a joint this far from where it was sent stops all motion.
    """

    thresholds: Thresholds = field(default_factory=Thresholds)
    poses: tuple[ReferencePose, ...] = REFERENCE_POSES
    samples: int = 15
    fps: float = 30.0
    still: float = 1.5
    max_attempts: int = 3
    speed: float = 30.0
    settle_seconds: float = 0.5
    stall: float = 10.0

    def __post_init__(self) -> None:
        if not self.poses:
            raise ValueError("the check needs at least one pose")
        positive = {
            "samples": self.samples,
            "fps": self.fps,
            "still": self.still,
            "max_attempts": self.max_attempts,
            "speed": self.speed,
            "stall": self.stall,
        }
        if bad := [name for name, value in positive.items() if not value > 0]:
            raise ValueError(f"{', '.join(bad)} must be positive")
        if self.settle_seconds < 0:
            raise ValueError("settle_seconds must not be negative")
        if self.speed / self.fps > MAX_STEP:
            raise ValueError(
                f"speed / fps = {self.speed / self.fps:g} per command exceeds {MAX_STEP:g}: "
                "lower speed or raise fps"
            )


def _bare(reading: Mapping[str, float]) -> dict[str, float]:
    """`{"shoulder_pan.pos": 1.0, ...}` → `{"shoulder_pan": 1.0, ...}`."""
    return {joint: float(reading[f"{joint}.pos"]) for joint in JOINTS}


def _dotted(values: Sequence[float]) -> dict[str, float]:
    return {f"{joint}.pos": float(value) for joint, value in zip(JOINTS, values, strict=True)}


def _record(arm: SO101Arm) -> ArmRecord:
    return ArmRecord(
        role=arm.role,
        port=arm.port,
        id=arm.arm_id,
        calibration_file=str(arm.calibration_path),
        calibration_sha256=arm.calibration_sha256,
    )


def _preflight(follower: SO101Arm, leader: SO101Arm, mode: Mode) -> None:
    """Refuse to start when a reading could not mean anything, or an arm cannot be moved by hand."""
    for arm in (follower, leader):
        if not arm.calibration_matches():
            raise BenchtopError(
                f"The {arm.role} '{arm.arm_id}' holds a different calibration from {arm.calibration_path}.",
                cause="The arm was calibrated under another id or folder, or a motor was replaced or reset; "
                "its readings would be meaningless.",
                fix=f"Calibrate it again: {calibrate_command(arm.role, arm.port, arm.arm_id)}",
            )
    stiff_leader = [joint for joint, on in leader.torque_enabled().items() if on]
    if stiff_leader:
        raise BenchtopError(
            f"The leader's torque is on ({', '.join(stiff_leader)}), so it cannot be moved by hand.",
            cause="A program that drives the leader left its torque on.",
            fix="Unplug the leader's power for five seconds and plug it back in (its motors start with the "
            "torque off), then run the check again.",
        )
    stiff = [joint for joint, on in follower.torque_enabled().items() if on]
    if stiff:
        cause = (
            "A LeRobot command left it on; the passive check never changes the torque itself."
            if mode == "passive"
            else "A LeRobot command left it on; configuring the motors for motion would let the arm drop for "
            "a moment."
        )
        raise BenchtopError(
            f"The follower's torque is on ({', '.join(stiff)}), so it cannot be posed by hand"
            + (" or configured safely." if mode == "active" else "."),
            cause=cause,
            fix="Hold the follower, unplug its power for five seconds and plug it back in (its motors start "
            "with the torque off), then run the check again.",
        )
    if mode == "active":
        _check_folded(_bare(follower.read_positions()))


class _Reader:
    """Reads both arms and asks again until a pose is held still."""

    def __init__(
        self,
        *,
        follower: SO101Arm,
        leader: SO101Arm,
        operator: Operator,
        settings: CheckSettings,
        mode: Mode,
        sleep: Callable[[float], None],
    ) -> None:
        self.follower = follower
        self.leader = leader
        self.operator = operator
        self.settings = settings
        self.mode = mode
        self.sleep = sleep

    def read_pose(self, index: int, pose: ReferencePose, goal: Sequence[float] | None = None) -> PoseCapture:
        settings = self.settings
        problem: str | None = None
        for attempt in range(1, settings.max_attempts + 1):
            step = PoseStep(index, len(settings.poses), pose, self.mode, attempt, problem)
            if not self.operator.pose(step):
                raise CheckStoppedError(
                    f"The calibration check stopped at pose {index} ({pose.name}).",
                    cause="You asked to stop.",
                    fix="Run the check again when the arms are ready.",
                )
            follower_readings: list[dict[str, float]] = []
            leader_readings: list[dict[str, float]] = []
            for sample in range(settings.samples):
                if sample:
                    self.sleep(1.0 / settings.fps)
                follower_readings.append(_bare(self.follower.read_positions()))
                leader_readings.append(_bare(self.leader.read_positions()))
            item = analysis.capture(
                index=index,
                name=pose.name,
                target=dict(zip(JOINTS, pose.target, strict=True)),
                follower=follower_readings,
                leader=leader_readings,
                attempts=attempt,
                goal=None if goal is None else dict(zip(JOINTS, goal, strict=True)),
            )
            if item.spread <= settings.still:
                return item
            problem = (
                f"The arms moved during the reading (a joint changed by {item.spread:.1f}, more than "
                f"{settings.still:g}). Hold both arms still until the reading ends."
            )
        raise CheckStoppedError(
            f"Pose {index} ({pose.name}) never stayed still for a reading "
            f"({settings.max_attempts} attempts).",
            cause=problem or "The arms moved during every reading.",
            fix="Rest your hands on the arms without pushing, or brace them, and run the check again.",
        )


class _Motion:
    """Drives the follower and remembers the last goal it was sent, so a stop or a park starts from there."""

    def __init__(
        self,
        follower: SO101Arm,
        settings: CheckSettings,
        sleep: Callable[[float], None],
        start: Sequence[float],
    ) -> None:
        self.follower = follower
        self.settings = settings
        self.sleep = sleep
        self.goal: tuple[float, ...] = tuple(start)

    def drive(self, target: Sequence[float]) -> None:
        """Move to `target` at the capped speed from the last goal sent, stopping if a joint falls behind."""
        tick = 1.0 / self.settings.fps
        for waypoint in ramp(self.goal, target, self.settings.speed * tick):
            # Recorded first: if the write is interrupted, the arm has this goal or the previous one.
            self.goal = waypoint
            self.follower.command(_dotted(waypoint))
            self.sleep(tick)
            self._check_tracking(waypoint)
        self.sleep(self.settings.settle_seconds)
        self._check_tracking(target)

    def resend(self) -> None:
        """Send the last goal again, so the arm has it whether or not an interrupted write reached it."""
        self.follower.command(_dotted(self.goal))

    def hold_here(self) -> None:
        """Stop where the arm is: its present reading becomes the goal (best effort: errors are ignored)."""
        with contextlib.suppress(OSError, RuntimeError):
            here = self.follower.read_positions()
            self.follower.command(here)
            self.goal = tuple(_bare(here).values())

    def _check_tracking(self, goal: Sequence[float]) -> None:
        reading = _bare(self.follower.read_positions())
        lagging = {
            joint: abs(reading[joint] - value)
            for joint, value in zip(JOINTS, goal, strict=True)
            if abs(reading[joint] - value) > self.settings.stall
        }
        if lagging:
            joint, gap = max(lagging.items(), key=lambda item: item[1])
            raise MotionStoppedError(
                f"Stopped the follower: {joint} is {gap:.0f} from where it was sent.",
                cause="Something blocks the arm (the table, a cable, a hand), or its calibration is far off.",
                fix="Clear the arm's path and run the check again; if it stops at the same place, run the "
                "passive check (without --allow-motion) first.",
            )


def _check_folded(start: Mapping[str, float]) -> None:
    """Refuse to move a follower that does not start folded (the start the paths were checked from)."""
    lift, elbow = start["shoulder_lift"], start["elbow_flex"]
    if lift > FOLDED_LIFT_MAX or elbow < FOLDED_ELBOW_MIN:
        raise BenchtopError(
            f"The follower does not start folded (shoulder_lift {lift:.0f}°, elbow_flex {elbow:.0f}°).",
            cause=f"The active check moves the follower only from its folded rest (shoulder_lift at "
            f"most {FOLDED_LIFT_MAX:g}°, elbow_flex at least {FOLDED_ELBOW_MIN:g}°), where its paths were "
            "checked.",
            fix="Fold the follower down onto its rest by hand (upper arm back, elbow bent) and run the check "
            "again.",
        )


def _active(reader: _Reader, settings: CheckSettings, sleep: Callable[[float], None]) -> list[PoseCapture]:
    follower = reader.follower
    start = tuple(_bare(follower.read_positions()).values())
    motion = _Motion(follower, settings, sleep, start)
    captures: list[PoseCapture] = []
    held = False
    error: BaseException | None = None
    try:
        follower.hold()
        held = True
        for index, pose in enumerate(settings.poses, start=1):
            motion.drive(pose.target)
            captures.append(reader.read_pose(index, pose, pose.target))
    except BaseException as caught:
        error = caught
        raise
    finally:
        if follower.holding:  # the torque is on (also when hold() failed part-way): park, support, release
            try:
                _park(reader, motion, start, stalled=not held or isinstance(error, MotionStoppedError))
            except BaseException as park_error:
                if error is None:
                    raise
                error.add_note(f"While stopping the follower: {park_error!r}")  # report the first error
    return captures


def _park(reader: _Reader, motion: _Motion, start: Sequence[float], *, stalled: bool) -> None:
    """Bring the follower back to its start, then ask the person to support it and let go (always).

    The way back starts from the last goal sent. After a stall, an error or a second Ctrl-C on the way, the
    follower holds where it is instead.
    """
    try:
        if stalled:
            motion.hold_here()
        else:
            try:
                motion.resend()
                motion.drive(start)
            except (MotionStoppedError, KeyboardInterrupt, OSError, RuntimeError):
                motion.hold_here()
        reader.operator.support_arm()
    finally:
        reader.follower.release()


def run_calib_check(
    follower: SO101Arm,
    leader: SO101Arm,
    operator: Operator,
    settings: CheckSettings | None = None,
    *,
    rehearsal: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> CalibCheckReport:
    """Run the calibration check and return its report.

    The mode follows the follower: opened with `allow_motion=True` it is `active`, otherwise `passive` and
    nothing is written to either arm.

    Args:
        follower: The follower, from `benchtop_core.compat.connect_so101`.
        leader: The leader, read-only.
        operator: Talks to the person.
        settings: How to read; the defaults when `None`.
        rehearsal: Mark the report as a rehearsal (simulated arms).
        sleep: Waits between readings and commands (tests pass a no-op).

    Returns:
        The report; its verdict is `fail` when any joint's largest offset reaches its threshold.

    Raises:
        BenchtopError: An arm's calibration does not match its file, or an arm's torque is on when it must be
            moved by hand.
        CheckStoppedError: The person declined the checklist, stopped, or a pose never stayed still.
        MotionStoppedError: Active mode: the follower fell behind where it was sent; it was held, then
            released.
    """
    settings = settings or CheckSettings()
    if leader.allow_motion:
        raise ValueError("the leader must be opened read-only")
    mode: Mode = "active" if follower.allow_motion else "passive"
    _preflight(follower, leader, mode)
    reader = _Reader(
        follower=follower, leader=leader, operator=operator, settings=settings, mode=mode, sleep=sleep
    )
    if mode == "active":
        if not operator.checklist(SAFETY_CHECKLIST):
            raise CheckStoppedError(
                "The active calibration check did not start: the safety checklist was not confirmed.",
                cause="Every item must be true before the follower moves.",
                fix="Fix what is not true and run again, or run the passive check (without --allow-motion).",
            )
        captures = _active(reader, settings, sleep)
    else:
        captures = [reader.read_pose(index, pose) for index, pose in enumerate(settings.poses, start=1)]
    results = analysis.joint_results(captures, settings.thresholds)
    return CalibCheckReport(
        created=now(),
        generator=__version__,
        mode=mode,
        rehearsal=rehearsal,
        follower=_record(follower),
        leader=_record(leader),
        thresholds=settings.thresholds,
        samples_per_pose=settings.samples,
        poses=captures,
        joints=results,
        verdict=analysis.verdict(results),
        notes=analysis.notes(captures, results),
    )
