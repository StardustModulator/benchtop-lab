# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Thresholds of the doctor's checks. Every report records the values it used, so results are reproducible."""

from pydantic import Field

from benchtop_core.schema import StrictModel
from benchtop_data.coverage import CoverageArea

__all__ = [
    "CalibrationConfig",
    "CameraConfig",
    "ChatterConfig",
    "CoverageConfig",
    "DoctorConfig",
    "ExposureConfig",
    "FrozenConfig",
    "IdleConfig",
    "JointConfig",
    "LagConfig",
    "LengthConfig",
    "SmoothnessConfig",
    "StartPoseConfig",
    "StatsConfig",
    "StrategyConfig",
    "SuccessConfig",
    "TimingConfig",
]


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


class LagConfig(StrictModel):
    """D6 · Action–state lag.

    Attributes:
        max_lag_frames: Largest accepted delay, in frames, between a commanded motion and the measured one.
        search_frames: Delays from −this to +this many frames are tried.
        min_correlation: Below this peak correlation of commanded and measured joint velocities, the state
            does not follow the action at all.
        min_motion_deg: An episode is examined only if the commanded position of some arm joint spans at least
            this many degrees.
        relative_motion: The same for robots other than the SO-101, as a fraction of each component's range.
    """

    max_lag_frames: int = Field(default=5, ge=0)
    search_frames: int = Field(default=15, ge=1)
    min_correlation: float = Field(default=0.3, gt=0, lt=1)
    min_motion_deg: float = Field(default=2.0, gt=0)
    relative_motion: float = Field(default=0.02, gt=0, lt=1)


class SmoothnessConfig(StrictModel):
    """D7 · Action smoothness.

    Attributes:
        spike_deg: An arm-joint action that sits this many degrees or more away from the midpoint of its two
            neighbours may be a spike (or a jump); `spike_robust_z` must hold too.
        spike_relative: The same for robots other than the SO-101, as a fraction of the component's range.
        spike_robust_z: A spike must also sit at least this many robust standard deviations (of the dataset's
            midpoint residuals for that joint) away from the midpoint of its neighbours.
        max_jitter: Largest accepted jitter index (0 for a smooth motion, 1 for pure frame-to-frame noise).
        min_motion_deg: The jitter index is computed only for episodes where some arm joint's command spans at
            least this many degrees (a still arm's sensor noise is not jitter).
        relative_motion: The same for robots other than the SO-101, as a fraction of each component's range.
        min_noise_deg: Noise below this standard deviation (degrees; about one STS3215 encoder step, 0.088°)
            is encoder quantisation, not jitter, and is left out of the jitter index.
        relative_min_noise: The same for robots other than the SO-101, as a fraction of each component's
            range.
        min_episodes: Fewest moving episodes to compare episodes with each other.
        robust_z: An episode is jerkier than the rest only if the robust z-score (median and MAD) of the log
            of its jitter index exceeds this; `min_ratio` and `min_outlier_jitter` must hold too.
        min_ratio: An episode is jerkier than the rest only if its jitter index is at least this many times
            the median of all episodes.
        min_outlier_jitter: An episode is jerkier than the rest only if its jitter index is at least this;
            smoother episodes are fine however they compare.
    """

    spike_deg: float = Field(default=10.0, gt=0)
    spike_relative: float = Field(default=0.1, gt=0, lt=1)
    spike_robust_z: float = Field(default=8.0, gt=0)
    max_jitter: float = Field(default=0.7, gt=0)
    min_motion_deg: float = Field(default=2.0, gt=0)
    relative_motion: float = Field(default=0.02, gt=0, lt=1)
    min_noise_deg: float = Field(default=0.1, ge=0)
    relative_min_noise: float = Field(default=0.0005, ge=0, lt=1)
    min_episodes: int = Field(default=5, ge=3)
    robust_z: float = Field(default=3.5, gt=0)
    min_ratio: float = Field(default=2.0, gt=1)
    min_outlier_jitter: float = Field(default=0.05, ge=0)


class ChatterConfig(StrictModel):
    """D8 · Gripper chatter.

    Attributes:
        min_swing_percent: A gripper move counts as a swing when it opens or closes by at least this many
            percentage points before turning back.
        relative_swing: The same for robots other than the SO-101, as a fraction of the gripper's range.
        min_swings: At least this many swings within `window_s` seconds is chatter.
        window_s: The length of the window, in seconds, that `min_swings` swings must fit in to be chatter.
    """

    min_swing_percent: float = Field(default=20.0, gt=0)
    relative_swing: float = Field(default=0.2, gt=0, lt=1)
    min_swings: int = Field(default=4, ge=2)
    window_s: float = Field(default=2.0, gt=0)


class SuccessConfig(StrictModel):
    """D9 · Success labels.

    Attributes:
        feature: The per-frame column that says whether the task has succeeded; an episode succeeded when it
            is true on at least one frame. LeRobot's simulation datasets call it `next.success`.
    """

    feature: str = Field(default="next.success", min_length=1)


class StrategyConfig(StrictModel):
    """D10 · Strategy consistency.

    Attributes:
        points: Every episode's arm path is resampled to this many points, and the straight line from its
            first to its last pose is subtracted, before comparing.
        band: Largest time shift dynamic time warping may make, as a fraction of the episode.
        separation: Groups of episodes are separate strategies when every link between them is longer than
            this many times the typical distance from an episode to its nearest neighbour.
        min_gap_deg: …and longer than this many degrees (DTW distance per point), so that tiny, harmless
            differences between near-identical episodes never count.
        relative_min_gap: The same for robots other than the SO-101, as a fraction of the arm joints' median
            range.
        min_group: Fewest episodes a strategy needs (smaller groups are odd episodes, not strategies)…
        min_group_fraction: …and the smallest share of the episodes it needs.
        min_episodes: Fewest episodes to look for strategies in.
        min_frames: Episodes with fewer finite frames than this are left out.
        max_episodes: Larger datasets are judged from this many episodes, evenly spread over the dataset
            (the comparison grows with the square of the number of episodes).
    """

    points: int = Field(default=64, ge=8, le=512)
    band: float = Field(default=0.1, ge=0, le=1)
    separation: float = Field(default=2.5, gt=1)
    min_gap_deg: float = Field(default=5.0, gt=0)
    relative_min_gap: float = Field(default=0.05, gt=0, lt=1)
    min_group: int = Field(default=3, ge=2)
    min_group_fraction: float = Field(default=0.1, gt=0, le=0.5)
    min_episodes: int = Field(default=6, ge=4)
    min_frames: int = Field(default=10, ge=2)
    max_episodes: int = Field(default=500, ge=10)


class CoverageConfig(StrictModel):
    """D11 · Workspace coverage.

    Attributes:
        rows: Cells of the coverage grid along the first coordinate (`x`, or the radius).
        cols: Cells along the second coordinate (`y`, or the direction).
        same_place_m: An object whose start position varies across episodes by less than this standard
            deviation (metres, along both axes) always starts in the same place.
        significance: A row, column or cell of the grid is under-covered when an even spread over the area
            would put so few starts in it with less than this probability, for the grid as a whole.
        margin_m: Start positions up to this far outside the area (metres) count in its nearest cell
            (measurement error).
        min_episodes: Fewest episodes with start positions to judge coverage on.
        area: The area the starts should cover (`benchtop_data.coverage.Rectangle` or `Sector`, in the frame
            of the positions); overrides the annotations file's `workspace`. Without either, D11 reports the
            area the starts span, and cannot tell whether part of the intended area is missing.
    """

    rows: int = Field(default=3, ge=1, le=20)
    cols: int = Field(default=3, ge=1, le=20)
    same_place_m: float = Field(default=0.005, gt=0)
    significance: float = Field(default=0.01, gt=0, lt=1)
    margin_m: float = Field(default=0.01, ge=0)
    min_episodes: int = Field(default=3, ge=2)
    area: CoverageArea | None = None


class StartPoseConfig(StrictModel):
    """D12 · Start-pose diversity.

    Attributes:
        identical_deg: Every arm joint's first-frame value varies across episodes by less than this standard
            deviation (degrees): the episodes all start from the same pose.
        relative_identical: The same for robots other than the SO-101, as a fraction of each component's
            range.
        min_episodes: Fewest episodes to judge diversity on.
    """

    identical_deg: float = Field(default=0.5, gt=0)
    relative_identical: float = Field(default=0.005, gt=0, lt=1)
    min_episodes: int = Field(default=3, ge=2)


class CameraConfig(StrictModel):
    """D13 · Camera stability.

    Attributes:
        max_shift: A camera moved when the image points of an episode sit farther than this from where they
            are in most episodes, as a fraction of the image width (0.02 = 13 px on a 640 px image).
        min_inliers: Fewest background features that must agree on a camera pose for it to count as measured.
        min_spread: Smallest share of a 4 × 4 grid over the picture that the agreeing features must cover; a
            pose that only one part of the picture agrees on may be an object that moved, so it is not judged.
        arm_mounted: Cameras with a word in their name that starts with one of these (`wristcam`, `leftWrist`,
            not `secondhand`) ride on the arm, so their view moves by design: D13 leaves them out; D14 skips
            their frame-to-frame exposure and blur and reports their brightness and focus between episodes as
            notes; D15 reports their frozen frames as notes (a close, plain surface can look still).
    """

    max_shift: float = Field(default=0.02, gt=0, lt=1)
    min_inliers: int = Field(default=12, ge=3)
    min_spread: float = Field(default=0.25, gt=0, le=1)
    arm_mounted: tuple[str, ...] = ("wrist", "gripper", "hand")


class ExposureConfig(StrictModel):
    """D14 · Exposure and blur.

    Attributes:
        max_brightness_ratio: An episode whose median brightness differs from most episodes' by more than
            this factor (either way) was lit or exposed differently.
        max_clipped: An episode whose typical frame has more than this fraction of its pixels crushed to
            black (or clipped to white) is too dark (or overexposed).
        jump_ratio: A brightness change by more than this factor from one frame to the next is a jump.
        hunt_ratio: Exposure swings of at least this factor count towards hunting.
        min_hunt_swings: At least this many swings within `hunt_window_s` seconds is exposure hunting.
        hunt_window_s: The window, in seconds, that `min_hunt_swings` swings must fit in.
        blur_ratio: A frame is blurred when its contrast-normalised sharpness is below this fraction of the
            camera's median over the dataset.
        max_blurred_fraction: An episode with more than this fraction of blurred frames is flagged.
        focus_ratio: An episode whose median sharpness is below this fraction of most episodes' is out of
            focus (or the lens is dirty).
        min_episodes: Fewest episodes to compare episodes with each other.
    """

    max_brightness_ratio: float = Field(default=1.35, gt=1)
    max_clipped: float = Field(default=0.5, gt=0, le=1)
    jump_ratio: float = Field(default=1.2, gt=1)
    hunt_ratio: float = Field(default=1.1, gt=1)
    min_hunt_swings: int = Field(default=4, ge=2)
    hunt_window_s: float = Field(default=2.0, gt=0)
    blur_ratio: float = Field(default=0.4, gt=0, lt=1)
    max_blurred_fraction: float = Field(default=0.1, ge=0, lt=1)
    focus_ratio: float = Field(default=0.5, gt=0, lt=1)
    min_episodes: int = Field(default=3, ge=2)


class FrozenConfig(StrictModel):
    """D15 · Frozen frames.

    Attributes:
        max_change: A frame is a copy of the previous one when at most this fraction of its pixels changed
            (by more than 12 of 255 luma levels).
        min_speed_deg: The arm is moving when some arm joint moved at least this many degrees since the
            previous frame; a copy while it moves is a repeated frame.
        relative_speed: The same for robots other than the SO-101, as a fraction of each component's range.
        min_travel_deg: A run of copies is a stall when some arm joint travelled at least this many degrees
            while the picture stood still.
        relative_travel: The same for robots other than the SO-101, as a fraction of each component's range.
        min_run_frames: A stall lasts at least this many repeated frames.
        max_fraction: An episode in which more than this fraction of the moving frames are copies repeats
            frames (the camera delivers fewer frames than the dataset's fps).
        min_response: A camera whose picture changes in fewer than this fraction of the moving frames does
            not see the arm, so its copies cannot be told from a still scene; D15 leaves it out.
        min_moving_frames: Fewest frames in which the arm moves (over the whole dataset) that D15 needs to
            judge a camera; with fewer it is skipped.
        joints: The joints whose motion counts, when the state names them: those that move the whole arm. A
            small wrist roll barely changes a static camera's picture. Without these names (another robot),
            every arm joint counts.
    """

    max_change: float = Field(default=0.001, ge=0, lt=1)
    min_speed_deg: float = Field(default=1.0, gt=0)
    relative_speed: float = Field(default=0.01, gt=0, lt=1)
    min_travel_deg: float = Field(default=2.0, gt=0)
    relative_travel: float = Field(default=0.02, gt=0, lt=1)
    min_run_frames: int = Field(default=3, ge=2)
    max_fraction: float = Field(default=0.1, gt=0, lt=1)
    min_response: float = Field(default=0.2, ge=0, lt=1)
    min_moving_frames: int = Field(default=30, ge=1)
    joints: tuple[str, ...] = ("shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos")


class StatsConfig(StrictModel):
    """D16 · Statistics sanity.

    Attributes:
        tolerance: Largest accepted difference between a statistic in `meta/stats.json` and the same
            statistic recomputed from the data (min, max, mean), as a fraction of the component's range.
        std_tolerance: Largest accepted relative difference of the standard deviation.
    """

    tolerance: float = Field(default=1e-3, gt=0, lt=1)
    std_tolerance: float = Field(default=0.01, gt=0, lt=1)


class CalibrationConfig(StrictModel):
    """D17 · Calibration fingerprint.

    Attributes:
        max_shift_deg: A rest pose that moved by more than this many degrees, persistently (from some episode
            on) or against the reference, is a different calibration; smaller shifts are left alone.
        relative_shift: The same for robots other than the SO-101, as a fraction of each component's range.
        rest_deg: The arm is at rest until some arm joint leaves its first value by more than this many
            degrees; the rest pose is the median over those frames.
        relative_rest: The same for robots other than the SO-101, as a fraction of each component's range.
        min_z: The shift must also exceed this many standard errors, given how much rest poses vary from
            episode to episode, so habits that vary widely are never mistaken for a recalibration.
        min_episodes: Fewest episodes on each side of a shift within one dataset (so one odd start is not a
            recalibration); a dataset needs twice this many to be checked without a reference.
    """

    max_shift_deg: float = Field(default=2.0, gt=0)
    relative_shift: float = Field(default=0.02, gt=0, lt=1)
    rest_deg: float = Field(default=1.0, gt=0)
    relative_rest: float = Field(default=0.01, gt=0, lt=1)
    min_z: float = Field(default=5.0, gt=0)
    min_episodes: int = Field(default=5, ge=2)


class DoctorConfig(StrictModel):
    """Thresholds for every check, grouped by check.

    Attributes:
        timing: D2 · FPS and timestamps.
        lengths: D3 · Episode length outliers.
        idle: D4 · Idle frames.
        joints: D5 · Joint limits and units.
        lag: D6 · Action–state lag.
        smoothness: D7 · Action smoothness.
        chatter: D8 · Gripper chatter.
        success: D9 · Success labels.
        strategy: D10 · Strategy consistency.
        coverage: D11 · Workspace coverage.
        start_pose: D12 · Start-pose diversity.
        camera: D13 · Camera stability.
        exposure: D14 · Exposure and blur.
        frozen: D15 · Frozen frames.
        stats: D16 · Statistics sanity.
        calibration: D17 · Calibration fingerprint.
    """

    timing: TimingConfig = TimingConfig()
    lengths: LengthConfig = LengthConfig()
    idle: IdleConfig = IdleConfig()
    joints: JointConfig = JointConfig()
    lag: LagConfig = LagConfig()
    smoothness: SmoothnessConfig = SmoothnessConfig()
    chatter: ChatterConfig = ChatterConfig()
    success: SuccessConfig = SuccessConfig()
    strategy: StrategyConfig = StrategyConfig()
    coverage: CoverageConfig = CoverageConfig()
    start_pose: StartPoseConfig = StartPoseConfig()
    camera: CameraConfig = CameraConfig()
    exposure: ExposureConfig = ExposureConfig()
    frozen: FrozenConfig = FrozenConfig()
    stats: StatsConfig = StatsConfig()
    calibration: CalibrationConfig = CalibrationConfig()
