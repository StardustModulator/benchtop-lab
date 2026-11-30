# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Thresholds of the doctor's checks. Every report records the values it used, so results are reproducible."""

from pydantic import Field

from benchtop_core.schema import StrictModel

__all__ = ["DoctorConfig", "IdleConfig", "JointConfig", "LengthConfig", "TimingConfig"]


class TimingConfig(StrictModel):
    """D2 · FPS and timestamps.

    Attributes:
        fps_tolerance: Largest accepted relative difference between the metadata fps and the frame rate the
            timestamps advance at (0.05 = 5%).
        gap_factor: A step longer than this many frame periods is a gap (dropped frames).
        jitter_tolerance: Largest accepted standard deviation of the frame period, as a fraction of it.
        start_tolerance_s: Largest accepted first timestamp of an episode, in seconds (LeRobot starts at 0).
    """

    fps_tolerance: float = Field(default=0.05, gt=0, lt=1)
    gap_factor: float = Field(default=1.5, gt=1)
    jitter_tolerance: float = Field(default=0.1, gt=0)
    start_tolerance_s: float = Field(default=1e-3, ge=0)


class LengthConfig(StrictModel):
    """D3 · Episode length outliers.

    Attributes:
        min_episodes: Fewest episodes to look for outliers in; with fewer, only the absolute rules apply.
        robust_z: An episode is an outlier when its robust z-score (median and MAD of the log length) exceeds
            this ...
        min_relative_deviation: ... and its length differs from the median by more than this fraction.
        min_length_s: Episodes shorter than this many seconds are flagged whatever the others look like.
    """

    min_episodes: int = Field(default=5, ge=3)
    robust_z: float = Field(default=3.5, gt=0)
    min_relative_deviation: float = Field(default=0.25, ge=0)
    min_length_s: float = Field(default=1.0, ge=0)


class IdleConfig(StrictModel):
    """D4 · Idle frames.

    Attributes:
        tolerance_deg: A frame is idle while every joint (state and action) stays within this distance of the
            first (or last) frame of the episode; degrees for arm joints, percentage points for the gripper.
        relative_tolerance: The same tolerance for robots other than the SO-101, as a fraction of each
            component's range over the dataset (units are unknown there).
        max_idle_s: Idle stretches at the start or end longer than this many seconds are flagged.
    """

    tolerance_deg: float = Field(default=1.0, gt=0)
    relative_tolerance: float = Field(default=0.01, gt=0, lt=1)
    max_idle_s: float = Field(default=1.0, ge=0)


class JointConfig(StrictModel):
    """D5 · Joint limits and units.

    Attributes:
        margin_deg: How far beyond an arm joint's range a value may go before it is an error.
        margin_percent: How far beyond 0 to 100 the gripper may go before it is an error.
        min_motion: A joint must move at least this much (in its recorded units) for the direction and unit
            heuristics to look at it.
        flip_correlation: Action and state of a joint whose correlation is below this move in opposite
            directions (one of them is flipped).
        grasp_gap_percent: A held gripper whose state and action differ by at least this many percentage
            points is gripping something (or flipped).
    """

    margin_deg: float = Field(default=5.0, ge=0)
    margin_percent: float = Field(default=5.0, ge=0)
    min_motion: float = Field(default=1.0, gt=0)
    flip_correlation: float = Field(default=-0.5, ge=-1, lt=0)
    grasp_gap_percent: float = Field(default=5.0, gt=0)


class DoctorConfig(StrictModel):
    """Thresholds for every check, grouped by check.

    Attributes:
        timing: D2 · FPS and timestamps.
        lengths: D3 · Episode length outliers.
        idle: D4 · Idle frames.
        joints: D5 · Joint limits and units.
    """

    timing: TimingConfig = TimingConfig()
    lengths: LengthConfig = LengthConfig()
    idle: IdleConfig = IdleConfig()
    joints: JointConfig = JointConfig()
