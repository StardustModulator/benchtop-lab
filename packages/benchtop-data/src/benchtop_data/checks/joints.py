# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D5 · Joint limits and units: SO-101 values in range, in the right units, the gripper the right way round.

Four signatures are looked for in `observation.state` and `action`:

- **Out of range**: a value further than a margin beyond the joint's range (`benchtop_data.so101`).
- **Radians**: every arm joint stays within ±π although the arm moves, so the values are radians where LeRobot
  expects degrees. Likewise a gripper that moves but stays within 0 to 1 is a fraction, not a percentage.
- **Opposite directions**: a joint whose action and state are strongly negatively correlated has one of them
  inverted (a calibration with the wrong drive direction, usually the leader).
- **Flipped gripper**: when the gripper closes on an object it stalls, so the measured opening stays *above*
  the command (0 = closed). If, in the stretches where the gripper is held still against something, the
  command is mostly *above* the measurement, both are probably recorded with 0 = open.
"""

import math
from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.config import DoctorConfig, JointConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.so101 import JOINT_NAMES, JOINT_RANGES, is_so101

__all__ = ["JointCheck", "grasp_gaps"]

type FloatArray = npt.NDArray[np.float64]

_ARM: Final = slice(0, 5)
_GRIPPER: Final = 5
_RADIAN_BOUND: Final = math.pi + 0.2
_RADIAN_MIN_SPAN: Final = 0.1
_HELD_STEP: Final = 0.5
_MIN_GRASPS: Final = 3
_MIN_ROWS: Final = 3
_FRACTION_LOW: Final = -0.05
_FRACTION_HIGH: Final = 1.05
_FRACTION_MIN_SPAN: Final = 0.5
_SMOOTH_STEP: Final = 0.05
_FLIPPED_SHARE: Final = 0.8


@dataclass(frozen=True, slots=True)
class _Feature:
    name: str
    values: FloatArray  # (frames, 6), all episodes
    episode_of_row: npt.NDArray[np.int64]

    def episodes_where(self, column: int, low: float, high: float) -> list[int]:
        """Episodes whose finite values in `column` all lie within `[low, high]`."""
        values = self.values[:, column]
        outside = np.isfinite(values) & ((values < low) | (values > high))
        return sorted(
            set(np.unique(self.episode_of_row).tolist()) - set(self.episode_of_row[outside].tolist())
        )


def grasp_gaps(state: FloatArray, action: FloatArray, *, min_gap: float, min_frames: int) -> list[float]:
    """Find the stretches where the gripper is held still with its measurement away from its command.

    Args:
        state: Measured gripper opening per frame.
        action: Commanded gripper opening per frame.
        min_gap: Smallest `|state − action|` that counts as being held against something.
        min_frames: Shortest stretch that counts.

    Returns:
        The median `state − action` of each stretch, in order: positive when the gripper is stopped short of
        a more closed command (normal for 0 = closed), negative when it is stopped short of a more open one.
    """
    if len(state) < _MIN_ROWS:
        return []
    still = np.zeros(len(state), bool)
    still[1:] = (np.abs(np.diff(state)) <= _HELD_STEP) & (np.abs(np.diff(action)) <= _HELD_STEP)
    gap = state - action
    blocked = still & (np.abs(gap) >= min_gap)
    medians = []
    start = None
    for frame, flag in enumerate([*blocked.tolist(), False]):
        if flag and start is None:
            start = frame
        elif not flag and start is not None:
            if frame - start >= min_frames:
                medians.append(float(np.median(gap[start:frame])))
            start = None
    return medians


class JointCheck(Check):
    """D5: SO-101 joint values inside the arm's range, in degrees (gripper 0 to 100), and not inverted."""

    id = "D5"
    title = "Joint limits and units"
    catches = "Values outside SO-101 ranges, radians recorded as degrees, flipped gripper or joints"
    weight = 20

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        reason = _dataset_skip_reason(dataset)
        if reason is not None:
            return reason
        for name in (STATE, ACTION):
            spec = dataset.features.get(name)
            if spec is None or not dataset.has(name):
                return f"the dataset has no {name} (see D1)"
            if spec.names != JOINT_NAMES or spec.shape != (len(JOINT_NAMES),):
                return f"{name} does not have the six SO-101 joint names (see D1)"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.joints
        features = [_stack(dataset, name) for name in (STATE, ACTION)]
        findings: list[Finding] = []
        any_scaled = False
        for feature in features:
            arm, gripper = self._arm_units(feature), self._gripper_units(feature)
            findings += [finding for finding in (arm, gripper) if finding is not None]
            any_scaled = any_scaled or arm is not None or gripper is not None
            findings += self._range(feature, settings, arm_scaled=arm is not None)
        state, action = features
        flipped = self._opposite(state, action, settings)
        findings += flipped
        if not flipped and not any_scaled:
            findings += self._gripper_orientation(dataset, settings)
        return findings

    def _arm_units(self, feature: _Feature) -> Finding | None:
        values = feature.values[np.isfinite(feature.values).all(axis=1)]
        if len(values) < _MIN_ROWS:
            return None
        arm = values[:, _ARM]
        span = float((arm.max(axis=0) - arm.min(axis=0)).max())
        if float(np.abs(arm).max()) > _RADIAN_BOUND or span < _RADIAN_MIN_SPAN:
            return None
        return self.finding(
            Severity.ERROR,
            f"{feature.name}: arm joints look like radians, not degrees",
            detail=f"Every arm joint stays within ±{number(_RADIAN_BOUND, 1)} although the arm moves "
            f"(by up to {number(span)}); in degrees that is a motion of a few degrees at most.",
            fix="convert with numpy.degrees before saving, or record with LeRobot's degree calibration "
            "(lerobot-record --robot.use_degrees=true, the default since LeRobot 0.7).",
        )

    def _gripper_units(self, feature: _Feature) -> Finding | None:
        grip = feature.values[:, _GRIPPER]
        grip = grip[np.isfinite(grip)]
        if len(grip) < _MIN_ROWS:
            return None
        low, high = float(grip.min()), float(grip.max())
        # The 10th to 90th percentile span, so occasional spikes on a closed gripper cannot reach it.
        p10, p90 = (float(v) for v in np.percentile(grip, [10, 90]))
        if low < _FRACTION_LOW or high > _FRACTION_HIGH or p90 - p10 < _FRACTION_MIN_SPAN:
            return None
        # A gripper driven in 0-1 units moves smoothly; a closed gripper's sensor noise jumps between frames.
        if float(np.median(np.abs(np.diff(grip)))) > _SMOOTH_STEP * (p90 - p10):
            return None
        return self.finding(
            Severity.WARNING,
            f"{feature.name}: the gripper looks like a 0 to 1 fraction, not 0 to 100",
            detail=f"gripper.pos moves between {number(low)} and {number(high)}; the SO-101 convention is "
            "0 = closed, 100 = open. (If the gripper really stays almost closed, ignore this warning.)",
            fix="multiply gripper.pos by 100 before saving.",
            episodes=feature.episodes_where(_GRIPPER, _FRACTION_LOW, _FRACTION_HIGH),
        )

    def _range(self, feature: _Feature, settings: JointConfig, *, arm_scaled: bool) -> list[Finding]:
        lines, episodes = [], set()
        for column, joint in enumerate(JOINT_RANGES):
            if arm_scaled and column != _GRIPPER:
                continue  # already reported as radians
            margin = settings.margin_percent if joint.unit == "percent" else settings.margin_deg
            values = feature.values[:, column]
            outside = (values < joint.low - margin) | (values > joint.high + margin)
            if not outside.any():
                continue
            episodes.update(np.unique(feature.episode_of_row[outside]).tolist())
            symbol = "%" if joint.unit == "percent" else "°"
            lines.append(
                f"{joint.name} reaches {number(float(np.nanmin(values)), 1)} to "
                f"{number(float(np.nanmax(values)), 1)}{symbol} (range {number(joint.low)} to "
                f"{number(joint.high)}{symbol}, margin {number(margin)})"
            )
        if not lines:
            return []
        return [
            self.finding(
                Severity.ERROR,
                f"{feature.name}: values outside the SO-101's range",
                detail="; ".join(lines) + f", in {episode_list(sorted(episodes))}.",
                fix="recalibrate the arm (lerobot-calibrate --robot.type=so101_follower --robot.port=… "
                "--robot.id=…) and re-record; values past the joint stops are "
                "calibration offsets or a different unit.",
                episodes=episodes,
            )
        ]

    def _opposite(self, state: _Feature, action: _Feature, settings: JointConfig) -> list[Finding]:
        rows = np.isfinite(state.values).all(axis=1) & np.isfinite(action.values).all(axis=1)
        inverted = []
        for column, name in enumerate(JOINT_NAMES):
            s, a = state.values[rows, column], action.values[rows, column]
            if len(s) < _MIN_ROWS or min(float(np.std(s)), float(np.std(a))) < settings.min_motion:
                continue
            correlation = float(np.corrcoef(s, a)[0, 1])
            if correlation < settings.flip_correlation:
                inverted.append(f"{name} (correlation {number(correlation)})")
        if not inverted:
            return []
        return [
            self.finding(
                Severity.ERROR,
                f"Action and state move in opposite directions for {plural(len(inverted), 'joint')}",
                detail=f"{', '.join(inverted)}: when the command goes up, the measured position goes "
                "down, so one of them is inverted.",
                fix="recalibrate the leader arm (lerobot-calibrate --teleop.type=so101_leader "
                "--teleop.port=… --teleop.id=…) and check the joint's drive direction, then re-record.",
            )
        ]

    def _gripper_orientation(self, dataset: DoctorDataset, settings: JointConfig) -> list[Finding]:
        min_frames = max(5, round(0.25 * dataset.fps))
        gaps: list[float] = []
        opening: list[int] = []  # episodes with a stretch where the command is more open than the gripper
        for episode in dataset.episodes:
            state, action = episode.get(STATE), episode.get(ACTION)
            if state is None or action is None or len(state) != len(action):
                continue
            found = grasp_gaps(
                state[:, _GRIPPER],
                action[:, _GRIPPER],
                min_gap=settings.grasp_gap_percent,
                min_frames=min_frames,
            )
            gaps += found
            if any(gap < 0 for gap in found):
                opening.append(episode.index)
        opener = sum(gap < 0 for gap in gaps)
        if len(gaps) < _MIN_GRASPS or opener < _FLIPPED_SHARE * len(gaps):
            return []
        return [
            self.finding(
                Severity.WARNING,
                "The gripper may be recorded the wrong way round (0 should be closed)",
                detail=f"In {opener} of {plural(len(gaps), 'stretch', 'stretches')} where the gripper is "
                "held still against something, the command is more open than the measured opening. A gripper "
                "closing on an object normally stalls short of a more closed command.",
                fix="if 0 means open in this dataset, store 100 − gripper.pos for state and action (and "
                "recalibrate the gripper); if the grasps really push outwards, ignore this warning.",
                episodes=opening,
            )
        ]


def _dataset_skip_reason(dataset: DoctorDataset) -> str | None:
    if dataset.robot_type is None:
        return "meta/info.json has no robot_type, so the joint ranges are unknown (see D1)"
    if not is_so101(dataset.robot_type):
        return f"robot type {dataset.robot_type!r} is not an SO-101, so its joint ranges are unknown"
    if not (math.isfinite(dataset.fps) and dataset.fps > 0):
        return "the metadata frame rate is not a positive number (see D2)"
    if not dataset.episodes:
        return "the dataset has no episodes (see D1)"
    return None


def _stack(dataset: DoctorDataset, name: str) -> _Feature:
    arrays = [episode.get(name) for episode in dataset.episodes]
    present = [(e.index, a) for e, a in zip(dataset.episodes, arrays, strict=True) if a is not None]
    values = np.concatenate([a for _, a in present]) if present else np.zeros((0, len(JOINT_NAMES)))
    owner = (
        np.concatenate([np.full(len(a), i, np.int64) for i, a in present])
        if present
        else np.zeros(0, np.int64)
    )
    return _Feature(name, values, owner)
