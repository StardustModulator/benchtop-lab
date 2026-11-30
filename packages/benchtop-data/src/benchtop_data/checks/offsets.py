# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D17 · Calibration fingerprint: episodes recorded with a different arm calibration.

Recalibrating the leader or the follower arm moves each joint's zero by a few degrees, so data recorded before
and after describe the same pose with different numbers, and a policy trained on both learns a blur of the
two. The signature of a calibration is, per arm joint, the median of `state − action` over frames where both
are still (`benchtop_data.calibration`). Within one dataset, episodes whose signature differs from the rest
are reported; given a reference fingerprint of the same arm (`calibration_reference=`), the dataset is also
compared with it. The gripper is left out: holding an object keeps it away from its command.
"""

import math
from dataclasses import dataclass
from typing import override

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

from benchtop_core.errors import BenchtopError
from benchtop_data.calibration import CalibrationFingerprint, JointOffset
from benchtop_data.checks._components import Layout, component_span, layout, layout_skip_reason
from benchtop_data.checks._text import delete_command, episode_list, number, plural
from benchtop_data.checks._video import level
from benchtop_data.config import CalibrationConfig, DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["CalibrationCheck", "JointOffsets", "episode_offsets", "fingerprint"]

type FloatArray = npt.NDArray[np.float64]

_MAD_TO_SD = 1.4826


@dataclass(frozen=True, slots=True)
class JointOffsets:
    """Per-episode joint offsets of a dataset.

    Attributes:
        names: The arm joints' names.
        episodes: Episode indices, one per row of `offsets`.
        offsets: `(episodes, joints)` medians of `state − action` over still frames; `nan` where a joint had
            too few still frames.
        limit: Per joint, the offset difference that means a different calibration (in its units).
        unit: `°` for an SO-101, otherwise empty (units unknown).
    """

    names: tuple[str, ...]
    episodes: tuple[int, ...]
    offsets: FloatArray
    limit: FloatArray
    unit: str


def _still(values: FloatArray, window: int, tolerance: FloatArray) -> npt.NDArray[np.bool_]:
    """Frames whose values stay within `tolerance` (per column) over the `window` frames centred on them."""
    frames = len(values)
    still = np.zeros(values.shape, bool)
    if frames < window:
        return still
    windows = sliding_window_view(values, window, axis=0)  # (frames - window + 1, columns, window)
    spread = windows.max(axis=2) - windows.min(axis=2)
    half = window // 2
    still[half : half + len(spread)] = spread <= tolerance
    return still


def _thresholds(
    dataset: DoctorDataset, components: Layout, settings: CalibrationConfig
) -> tuple[FloatArray, ...]:
    count = len(components.arm)
    if components.so101:
        return np.full(count, settings.still_deg), np.full(count, settings.max_offset_deg)
    spans = component_span(dataset, STATE, components.arm)
    spans = np.where(spans > 0, spans, np.nan)
    return spans * settings.relative_still, spans * settings.relative_offset


def episode_offsets(dataset: DoctorDataset, config: DoctorConfig | None = None) -> JointOffsets | None:
    """Measure every episode's joint offsets (`state − action` while still), per arm joint.

    Args:
        dataset: The dataset; it needs `observation.state` and `action` with the same components.
        config: Thresholds (defaults: `DoctorConfig()`).

    Returns:
        The offsets, or `None` when the state and action cannot be compared (see D1).
    """
    settings = (config or DoctorConfig()).calibration
    components = layout(dataset, STATE, ACTION)
    if components is None or not components.arm or not dataset.has(STATE, ACTION):
        return None
    columns = list(components.arm)
    still_limit, offset_limit = _thresholds(dataset, components, settings)
    rows = []
    for episode in dataset.episodes:
        state, action = episode.get(STATE), episode.get(ACTION)
        offsets = np.full(len(columns), np.nan)
        if state is not None and action is not None and len(state) == len(action):
            s, a = state[:, columns], action[:, columns]
            still = _still(s, settings.still_window, still_limit) & _still(
                a, settings.still_window, still_limit
            )
            difference = s - a
            for k in range(len(columns)):
                usable = still[:, k] & np.isfinite(difference[:, k])
                if usable.sum() >= settings.min_still_frames:
                    offsets[k] = float(np.median(difference[usable, k]))
        rows.append(offsets)
    return JointOffsets(
        names=tuple(components.names[c] for c in columns),
        episodes=tuple(e.index for e in dataset.episodes),
        offsets=np.asarray(rows, np.float64).reshape(len(rows), len(columns)),
        limit=offset_limit,
        unit="°" if components.so101 else "",
    )


def fingerprint(dataset: DoctorDataset, config: DoctorConfig | None = None) -> CalibrationFingerprint:
    """Measure a dataset's joint-offset signature, to save as the reference for later recordings.

    Args:
        dataset: A dataset recorded with the calibration to remember.
        config: Thresholds (defaults: `DoctorConfig()`).

    Returns:
        The fingerprint: per arm joint, the median offset over episodes and its spread.

    Raises:
        BenchtopError: If the state and action cannot be compared, or no joint was ever still long enough.
    """
    measured = episode_offsets(dataset, config)
    joints = []
    if measured is not None:
        for k, name in enumerate(measured.names):
            values = measured.offsets[:, k]
            values = values[np.isfinite(values)]
            if len(values):
                centre = float(np.median(values))
                spread = _MAD_TO_SD * float(np.median(np.abs(values - centre)))
                joints.append(JointOffset(name=name, offset=centre, spread=spread, episodes=len(values)))
    if not joints:
        raise BenchtopError(
            f"Cannot fingerprint the calibration of {dataset.source}.",
            cause="it needs observation.state and action with the same joints, and an arm that is still for "
            "a moment in some episodes.",
            fix="fingerprint a dataset of joint-position teleoperation (run the doctor's D1 and D4 first).",
        )
    return CalibrationFingerprint(source=dataset.source, robot_type=dataset.robot_type, joints=tuple(joints))


class CalibrationCheck(Check):
    """D17: every episode was recorded with the same calibration (and the reference's, when given)."""

    id = "D17"
    title = "Calibration fingerprint"
    catches = (
        "Episodes recorded after the arm was recalibrated (joint offsets differ from the rest or a reference)"
    )
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        reason = layout_skip_reason(dataset, STATE, ACTION)
        if reason is not None:
            return reason
        components = layout(dataset, STATE, ACTION)
        if components is not None and not components.arm:
            return f"{STATE} has no arm joints"
        minimum = config.calibration.min_episodes
        if dataset.calibration_reference is None and len(dataset.episodes) < minimum:
            return (
                f"comparing calibrations needs at least {plural(minimum, 'episode')} or a reference "
                "fingerprint (calibration_reference=...)"
            )
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        measured = episode_offsets(dataset, config)
        if measured is None:  # pragma: no cover - skip_reason rules this out
            return []
        if not np.isfinite(measured.offsets).any():
            return [
                self.finding(
                    Severity.INFO,
                    "The arm is never still long enough to fingerprint its calibration",
                    detail=f"No arm joint has {plural(config.calibration.min_still_frames, 'still frame')} "
                    "(action and state both steady) in any episode, so joint offsets cannot be measured.",
                    fix="nothing to do; pause briefly at the start or end of an episode to make it "
                    "measurable.",
                )
            ]
        findings = self._within(dataset, measured, config.calibration)
        if dataset.calibration_reference is not None:
            findings.extend(self._against(dataset, measured, dataset.calibration_reference))
        return findings

    def _within(
        self, dataset: DoctorDataset, measured: JointOffsets, settings: CalibrationConfig
    ) -> list[Finding]:
        shifts: dict[int, dict[str, float]] = {}
        for k, name in enumerate(measured.names):
            values = measured.offsets[:, k]
            finite = np.flatnonzero(np.isfinite(values))
            if len(finite) < settings.min_episodes or not np.isfinite(measured.limit[k]):
                continue
            usual = level(values[finite], float(measured.limit[k]))
            steps = np.abs(np.diff(values[finite]))
            noise = _MAD_TO_SD * float(np.median(steps)) / math.sqrt(2) if len(steps) else 0.0
            threshold = max(float(measured.limit[k]), settings.robust_z * noise)
            for position in finite:
                if abs(values[position] - usual) > threshold:
                    shifts.setdefault(measured.episodes[position], {})[name] = float(values[position] - usual)
        if not shifts:
            return []
        per_joint: dict[str, list[float]] = {}
        for joints in shifts.values():
            for name, shift in joints.items():
                per_joint.setdefault(name, []).append(shift)
        described = ", ".join(
            f"{name} by {self._signed(float(np.median(values)), measured.unit)}"
            for name, values in sorted(per_joint.items(), key=lambda item: -abs(float(np.median(item[1]))))
        )
        episodes = sorted(shifts)
        return [
            self.finding(
                Severity.WARNING,
                "Some episodes were recorded with a different calibration",
                detail=f"In {episode_list(episodes)} the still arm settles at a different offset from its "
                f"command than in the rest of the dataset ({described}; median shifts). The arm (leader or "
                "follower) was probably recalibrated between sessions, so the same pose reads differently.",
                fix="keep one calibration per dataset: re-record these episodes with the calibration of the "
                f"rest, or delete them: {delete_command(dataset.repo_id, dataset.path, episodes)}",
                episodes=episodes,
            )
        ]

    def _against(
        self, dataset: DoctorDataset, measured: JointOffsets, reference: CalibrationFingerprint
    ) -> list[Finding]:
        shared = [
            (k, name, entry) for k, name in enumerate(measured.names) if (entry := reference.offset(name))
        ]
        if not shared:
            return [
                self.finding(
                    Severity.INFO,
                    "The reference fingerprint has no joints in common with this dataset",
                    detail=f"The reference ({reference.source or 'unnamed'}) measured "
                    f"{', '.join(j.name for j in reference.joints)}; this dataset has "
                    f"{', '.join(measured.names)}.",
                    fix="pass the fingerprint of a dataset recorded with this arm.",
                )
            ]
        differing: dict[str, float] = {}
        episodes: set[int] = set()
        for k, name, entry in shared:
            values = measured.offsets[:, k]
            finite = values[np.isfinite(values)]
            if not len(finite) or not np.isfinite(measured.limit[k]):
                continue
            shift = float(np.median(finite)) - entry.offset
            if abs(shift) > measured.limit[k]:
                differing[name] = shift
                episodes.update(
                    measured.episodes[p]
                    for p in np.flatnonzero(np.abs(values - entry.offset) > measured.limit[k])
                )
        if not differing:
            return []
        described = ", ".join(
            f"{name} by {self._signed(shift, measured.unit)}"
            for name, shift in sorted(differing.items(), key=lambda item: -abs(item[1]))
        )
        return [
            self.finding(
                Severity.WARNING,
                "The calibration differs from the reference arm's",
                detail=f"Compared with the reference fingerprint ({reference.source or 'unnamed'}), the "
                "still "
                f"arm settles at a different offset from its command: {described} (median over episodes; the "
                f"tolerance is {number(float(np.nanmin(measured.limit)), 1)}{measured.unit}). The arm was "
                "recalibrated since the reference was recorded, or it is a different arm.",
                fix="if both datasets will train one policy, recalibrate with the reference's calibration "
                "files (in ~/.cache/huggingface/lerobot/calibration) and re-record; otherwise train on them "
                "separately.",
                episodes=sorted(episodes),
            )
        ]

    def _signed(self, value: float, unit: str) -> str:
        return f"{'+' if value > 0 else ''}{number(value, 1)}{unit}"
