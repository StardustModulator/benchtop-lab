# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`CalibCheckReport` v1: what `benchtop real calib-check` measured (JSON Schema `calib-check.schema.json`).

An *offset* is the follower's reading minus the leader's reading with both arms in the same physical pose.
With perfect calibrations it is 0 on every joint; a joint whose largest offset reaches the threshold (3° for
arm joints, 5 points of opening for the gripper) fails, and one failing joint fails the check (P8's rubric
asks for offsets under 3° on every joint). Loading a report checks that its statuses and verdict follow from
its offsets, so an edited number does not load as a pass.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from benchtop_core.schema import StrictModel, VersionedModel

__all__ = [
    "ArmRecord",
    "CalibCheckReport",
    "JointResult",
    "Mode",
    "PoseCapture",
    "Thresholds",
    "Verdict",
]

Mode = Literal["passive", "active"]
"""`passive`: a person moves both arms into each pose by hand. `active`: the follower drives itself to each
pose (`--allow-motion`) and the person matches the leader to it."""

Verdict = Literal["pass", "fail"]

JointValues = dict[str, float]
"""Joint name (`shoulder_pan` … `gripper`) → value in LeRobot units."""


class ArmRecord(StrictModel):
    """Which arm was read, and the calibration it was read through.

    Attributes:
        role: `follower` or `leader`.
        port: Serial port, e.g. `/dev/ttyACM0` (`rehearsal` for a rehearsal).
        id: The id the arm was calibrated with.
        calibration_file: The LeRobot calibration file, `<id>.json`.
        calibration_sha256: SHA-256 of that file, so a later evaluation log can show it used the same
            calibration.
    """

    role: Literal["follower", "leader"]
    port: str
    id: str = Field(min_length=1)
    calibration_file: str
    calibration_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Thresholds(StrictModel):
    """The largest offset a joint may show and still pass.

    Attributes:
        degrees: For the five arm joints, in degrees.
        gripper: For the gripper, in points of opening (0 closed to 100 open).
    """

    degrees: float = Field(default=3.0, gt=0)
    gripper: float = Field(default=5.0, gt=0)

    def for_joint(self, joint: str) -> float:
        """The threshold of one joint."""
        return self.gripper if joint == "gripper" else self.degrees


class PoseCapture(StrictModel):
    """Both arms read in one pose (the mean of several readings while the arms were still).

    Attributes:
        index: Position in the check, from 1.
        name: The reference pose's name.
        target: The pose's joint targets (a guide when posing by hand; the follower's goals when active).
        follower: The follower's mean reading.
        leader: The leader's mean reading.
        offset: Follower minus leader, per joint.
        spread: The largest change of any joint of either arm during the capture (degrees or points): how
            still the arms were.
        attempts: Captures needed before the arms were still enough.
        tracking_error: Active mode only: the follower's goal minus its reading (how far below its goal the
            servo settles, mostly gravity); `null` in passive mode.
    """

    index: int = Field(ge=1)
    name: str
    target: JointValues
    follower: JointValues
    leader: JointValues
    offset: JointValues
    spread: float = Field(ge=0)
    attempts: int = Field(ge=1)
    tracking_error: JointValues | None = None


class JointResult(StrictModel):
    """One joint over every pose.

    Attributes:
        joint: Joint name.
        unit: `deg`, or `percent` for the gripper.
        mean_offset: Mean signed offset (follower minus leader): the calibration bias.
        mean_abs_offset: Mean absolute offset.
        max_abs_offset: Largest absolute offset; compared with the threshold.
        worst_pose: The pose with the largest absolute offset.
        threshold: The joint's threshold.
        status: `pass` when `max_abs_offset < threshold`, else `fail`.
        outside_limits: Poses where either arm read this joint outside the SO-101's joint limits (a sign the
            calibration's range or zero is wrong).
    """

    joint: str
    unit: Literal["deg", "percent"]
    mean_offset: float
    mean_abs_offset: float = Field(ge=0)
    max_abs_offset: float = Field(ge=0)
    worst_pose: str
    threshold: float = Field(gt=0)
    status: Verdict
    outside_limits: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _status_follows_offset(self) -> Self:
        expected = "pass" if self.max_abs_offset < self.threshold else "fail"
        if self.status != expected:
            raise ValueError(
                f"{self.joint}: status {self.status!r} does not follow from max_abs_offset "
                f"{self.max_abs_offset} and threshold {self.threshold} (expected {expected!r})"
            )
        return self


class CalibCheckReport(VersionedModel):
    """The calibration check of one leader–follower pair.

    Attributes:
        schema_version: Version of this document's format.
        kind: Always `benchtop-calib-check`.
        created: When the check ran (with its time zone).
        generator: The `benchtop-real` version that ran it.
        mode: `passive` or `active`.
        rehearsal: Whether two simulated arms were read instead of real ones (`--rehearse`).
        follower: The follower arm.
        leader: The leader arm.
        thresholds: The thresholds used.
        samples_per_pose: Readings averaged per arm in each pose.
        poses: One capture per reference pose, in order.
        joints: One result per joint, `shoulder_pan` … `gripper`.
        verdict: `pass` when every joint passes.
        notes: Remarks for the reader (poses far from their targets, joints outside their limits).
    """

    schema_version: Literal[1] = 1
    kind: Literal["benchtop-calib-check"] = "benchtop-calib-check"
    created: AwareDatetime
    generator: str
    mode: Mode
    rehearsal: bool = False
    follower: ArmRecord
    leader: ArmRecord
    thresholds: Thresholds
    samples_per_pose: int = Field(ge=1)
    poses: list[PoseCapture] = Field(min_length=1)
    joints: list[JointResult] = Field(min_length=6, max_length=6)
    verdict: Verdict
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.follower.role != "follower" or self.leader.role != "leader":
            raise ValueError("follower and leader must have the roles 'follower' and 'leader'")
        for result in self.joints:
            if result.threshold != self.thresholds.for_joint(result.joint):
                raise ValueError(f"{result.joint}: threshold {result.threshold} is not the report's")
        expected = "pass" if all(result.status == "pass" for result in self.joints) else "fail"
        if self.verdict != expected:
            raise ValueError(
                f"verdict {self.verdict!r} does not follow from the joints (expected {expected!r})"
            )
        return self

    @property
    def failing(self) -> list[JointResult]:
        """The joints that failed."""
        return [result for result in self.joints if result.status == "fail"]


def now() -> datetime:
    """The current time with the local time zone (the report's `created`)."""
    return datetime.now().astimezone()
