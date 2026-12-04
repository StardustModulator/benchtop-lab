# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure statistics of the calibration check: captures → per-joint offsets, limits and the verdict."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING, Final, Literal

from benchtop_real.calib.models import JointResult, PoseCapture, Thresholds, Verdict
from benchtop_sim.so101 import JOINT_LIMITS, JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "FAR_FROM_TARGET",
    "LIMIT_TOLERANCE",
    "REAL_LIMITS",
    "JointRange",
    "capture",
    "joint_results",
    "notes",
    "verdict",
]

FAR_FROM_TARGET: Final = 20.0
"""A pose read this far (degrees or points) from its target on some joint gets a note: harmless for the check,
which compares the two arms, but the pose covered less of the joint's range than planned."""

LIMIT_TOLERANCE: Final = 1.0
"""How far past a joint limit a reading may go before it is flagged (servo ticks and rounding)."""


@dataclass(frozen=True, slots=True)
class JointRange:
    """Where a real SO-101 joint can read.

    Attributes:
        joint: Joint name.
        low: Lowest reading.
        high: Highest reading.
        unit: `deg`, or `percent` for the gripper.
    """

    joint: str
    low: float
    high: float
    unit: Literal["deg", "percent"]


REAL_LIMITS: Final[tuple[JointRange, ...]] = tuple(
    JointRange(limit.name, -180.0, 180.0, limit.unit)
    if limit.name == "wrist_roll"  # calibrated over the motor's full turn on a real arm (as the doctor's D5)
    else JointRange(limit.name, limit.lerobot_min, limit.lerobot_max, limit.unit)
    for limit in JOINT_LIMITS
)
"""The simulator's joint limits in LeRobot units, with the wrist roll widened to ±180°."""


def capture(
    *,
    index: int,
    name: str,
    target: Mapping[str, float],
    follower: Sequence[Mapping[str, float]],
    leader: Sequence[Mapping[str, float]],
    attempts: int,
    goal: Mapping[str, float] | None = None,
) -> PoseCapture:
    """Summarise the readings of one pose.

    Args:
        index: Position of the pose in the check, from 1.
        name: The pose's name.
        target: The pose's targets, keyed by joint name.
        follower: The follower's readings, keyed by joint name (at least one).
        leader: The leader's readings, as many as the follower's.
        attempts: Captures this pose took.
        goal: Active mode: the goal the follower was holding, for its tracking error.

    Returns:
        Mean readings, offsets, spread and tracking error.
    """
    if not follower or len(follower) != len(leader):
        raise ValueError("capture needs the same number (at least one) of follower and leader readings")
    mean_follower = {joint: fmean(reading[joint] for reading in follower) for joint in JOINTS}
    mean_leader = {joint: fmean(reading[joint] for reading in leader) for joint in JOINTS}
    spread = max(
        max(reading[joint] for reading in readings) - min(reading[joint] for reading in readings)
        for readings in (follower, leader)
        for joint in JOINTS
    )
    return PoseCapture(
        index=index,
        name=name,
        target={joint: float(target[joint]) for joint in JOINTS},
        follower=mean_follower,
        leader=mean_leader,
        offset={joint: mean_follower[joint] - mean_leader[joint] for joint in JOINTS},
        spread=spread,
        attempts=attempts,
        tracking_error=None
        if goal is None
        else {joint: goal[joint] - mean_follower[joint] for joint in JOINTS},
    )


def joint_results(captures: Sequence[PoseCapture], thresholds: Thresholds) -> list[JointResult]:
    """One result per joint over every capture.

    Args:
        captures: The poses read (at least one).
        thresholds: The thresholds to apply.

    Returns:
        Results in `shoulder_pan … gripper` order.
    """
    if not captures:
        raise ValueError("joint_results needs at least one capture")
    results = []
    for limits in REAL_LIMITS:
        joint = limits.joint
        offsets = [item.offset[joint] for item in captures]
        worst = max(captures, key=lambda item: abs(item.offset[joint]))
        largest = abs(worst.offset[joint])
        threshold = thresholds.for_joint(joint)
        outside = [
            item.name
            for item in captures
            if any(
                value < limits.low - LIMIT_TOLERANCE or value > limits.high + LIMIT_TOLERANCE
                for value in (item.follower[joint], item.leader[joint])
            )
        ]
        results.append(
            JointResult(
                joint=joint,
                unit=limits.unit,
                mean_offset=fmean(offsets),
                mean_abs_offset=fmean(abs(value) for value in offsets),
                max_abs_offset=largest,
                worst_pose=worst.name,
                threshold=threshold,
                status="pass" if largest < threshold else "fail",
                outside_limits=outside,
            )
        )
    return results


def verdict(results: Sequence[JointResult]) -> Verdict:
    """`pass` when every joint passes."""
    return "pass" if all(result.status == "pass" for result in results) else "fail"


def notes(captures: Sequence[PoseCapture], results: Sequence[JointResult]) -> list[str]:
    """Remarks for the report: joints read outside their limits, poses far from their targets."""
    remarks = [
        f"{result.joint} read outside the SO-101's limits in {', '.join(result.outside_limits)}: recalibrate "
        "the arm whose reading is out of range."
        for result in results
        if result.outside_limits
    ]
    for item in captures:
        far = [joint for joint in JOINTS if abs(item.leader[joint] - item.target[joint]) > FAR_FROM_TARGET]
        if far:
            remarks.append(
                f"Pose {item.index} ({item.name}) was more than {FAR_FROM_TARGET:g} from its target on "
                f"{', '.join(far)}. The check still counts it (it compares the two arms), but that pose "
                "covered less of those joints' range than planned."
            )
    return remarks
