# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D17 · Calibration fingerprint: episodes recorded with a different arm calibration.

Recalibrating an SO-101 moves each joint's zero by a few degrees, so data recorded before and after describe
the same pose with different numbers, and a policy trained on both learns a blur of the two. The signature of
a calibration is, per arm joint, the *rest pose*: where the arm is before it first moves, which operators keep
out of habit (`benchtop_data.calibration`). Within one dataset D17 looks for one persistent shift, a step from
some episode on that is larger than `calibration.max_shift_deg` and stands well clear of how much rest poses
vary from episode to episode; given a reference fingerprint of the same arm (`calibration_reference=`), it
also compares the dataset with it. A single odd start is not a recalibration, and rest poses that vary widely
never look like one. Rest poses that creep steadily over the recording (a straight line fits them at least as
well as a step) are not a recalibration either; they are noted as a drift. The gripper is left out: whether it
starts open is a habit, not a calibration.

Why not `state − action`? In leader–follower teleoperation both arms read through their own calibration and
the follower settles where its own reading equals the command, so their difference does not change when either
arm is recalibrated (ADR-026).
"""

import math
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_core.errors import BenchtopError
from benchtop_data.calibration import CalibrationFingerprint, JointRest
from benchtop_data.changepoint import (
    FLOOR,
    MEDIAN_SE,
    Drift,
    RestPoses,
    Shift,
    largest_shift,
    robust_spread,
    steady_drift,
)
from benchtop_data.checks._components import Layout, component_span, layout
from benchtop_data.checks._text import delete_command, episode_list, number, plural
from benchtop_data.config import CalibrationConfig, DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.so101 import is_so101

__all__ = [
    "CalibrationCheck",
    "Drift",
    "RestPoses",
    "Shift",
    "fingerprint",
    "largest_shift",
    "rest_poses",
    "steady_drift",
]

type FloatArray = npt.NDArray[np.float64]

_CALIBRATION_FILES: Final = "~/.cache/huggingface/lerobot/calibration"


def _feature(dataset: DoctorDataset) -> str | None:
    """The state if it is usable, otherwise the action (what the leader arm read)."""
    for name in (STATE, ACTION):
        if dataset.has(name) and layout(dataset, name) is not None:
            return name
    return None


def _limits(
    dataset: DoctorDataset, feature: str, parts: Layout, settings: CalibrationConfig
) -> tuple[FloatArray, ...]:
    """Per arm joint: the movement that ends the rest, and the shift that means another calibration."""
    count = len(parts.arm)
    if parts.so101:
        return np.full(count, settings.rest_deg), np.full(count, settings.max_shift_deg)
    spans = component_span(dataset, feature, parts.arm)
    spans = np.where(spans > 0, spans, np.nan)  # a joint that never moves has no scale: left out
    return spans * settings.relative_rest, spans * settings.relative_shift


def _rest(values: FloatArray, tolerance: FloatArray) -> FloatArray:
    """The median pose over the frames before any joint leaves its first value by more than `tolerance`.

    Rows with a missing reading are left out first, so one glitch does not lose the episode.
    """
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        return np.full(values.shape[1], np.nan)
    moved = np.flatnonzero((np.abs(values - values[0]) > tolerance).any(axis=1))
    stop = int(moved[0]) if len(moved) else len(values)
    return np.asarray(np.median(values[: max(stop, 1)], axis=0), np.float64)


def rest_poses(dataset: DoctorDataset, config: DoctorConfig | None = None) -> RestPoses | None:
    """Measure every episode's rest pose (the arm before it first moves), per arm joint.

    Args:
        dataset: The dataset; it needs `observation.state` (or, without it, `action`) with arm joints.
        config: Thresholds (defaults: `DoctorConfig()`).

    Returns:
        The rest poses in episode order, or `None` when there is no usable arm feature (see D1).
    """
    settings = (config or DoctorConfig()).calibration
    feature = _feature(dataset)
    parts = None if feature is None else layout(dataset, feature)
    if feature is None or parts is None or not parts.arm:
        return None
    columns = list(parts.arm)
    tolerance, limit = _limits(dataset, feature, parts, settings)
    ordered = sorted(dataset.episodes, key=lambda episode: episode.index)
    rows = []
    for episode in ordered:
        values = episode.get(feature)
        rows.append(
            _rest(values[:, columns], tolerance) if values is not None else np.full(len(columns), np.nan)
        )
    return RestPoses(
        feature=feature,
        names=tuple(parts.names[c] for c in columns),
        episodes=tuple(e.index for e in ordered),
        poses=np.asarray(rows, np.float64).reshape(len(rows), len(columns)),
        limit=limit,
        unit="°" if parts.so101 else "",
    )


def fingerprint(dataset: DoctorDataset, config: DoctorConfig | None = None) -> CalibrationFingerprint:
    """Measure a dataset's rest-pose signature, to save as the reference for later recordings.

    Args:
        dataset: A dataset recorded with the calibration to remember.
        config: Thresholds (defaults: `DoctorConfig()`).

    Returns:
        The fingerprint: per arm joint, the median rest pose over episodes and its spread.

    Raises:
        BenchtopError: If the dataset has no usable arm feature or no episode with frames.
    """
    measured = rest_poses(dataset, config)
    joints = []
    if measured is not None:
        for k, name in enumerate(measured.names):
            values = measured.poses[:, k]
            values = values[np.isfinite(values)]
            if len(values):
                joints.append(
                    JointRest(
                        name=name,
                        rest=float(np.median(values)),
                        spread=robust_spread(values),
                        episodes=len(values),
                    )
                )
    if not joints:
        raise BenchtopError(
            f"Cannot fingerprint the calibration of {dataset.source}.",
            cause="it needs episodes with frames of observation.state (or action) naming the arm joints.",
            fix="fingerprint a dataset of joint-position teleoperation (run the doctor's D1 first).",
        )
    return CalibrationFingerprint(source=dataset.source, robot_type=dataset.robot_type, joints=tuple(joints))


class CalibrationCheck(Check):
    """D17: every episode was recorded with the same calibration (and the reference's, when given)."""

    id = "D17"
    title = "Calibration fingerprint"
    catches = "Episodes recorded after the arm was recalibrated (the rest pose shifts from some episode on)"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        if not dataset.episodes:
            return "the dataset has no episodes (see D1)"
        feature = _feature(dataset)
        if feature is None:
            return f"the dataset has neither a usable {STATE} nor {ACTION} (see D1)"
        parts = layout(dataset, feature)
        if parts is not None and not parts.arm:
            return f"{feature} has no arm joints"
        minimum = 2 * config.calibration.min_episodes
        if dataset.calibration_reference is None and len(dataset.episodes) < minimum:
            return (
                f"comparing calibrations needs at least {plural(minimum, 'episode')} or a reference "
                "fingerprint (calibration_reference=...)"
            )
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        measured = rest_poses(dataset, config)
        if measured is None:  # pragma: no cover - skip_reason rules this out
            return []
        findings = self._within(dataset, measured, config.calibration)
        if dataset.calibration_reference is not None:
            findings.extend(
                self._against(measured, dataset.calibration_reference, config.calibration, dataset.robot_type)
            )
        return findings

    def _within(self, dataset: DoctorDataset, rest: RestPoses, settings: CalibrationConfig) -> list[Finding]:
        shift = largest_shift(rest, settings)
        measured = [rest.episodes[p] for p in np.flatnonzero(np.isfinite(rest.poses).all(axis=1))]
        moved: npt.NDArray[np.bool_] = np.zeros(len(rest.names), np.bool_)
        if shift is not None:
            moved = shift.moved & (shift.z >= settings.min_z) & ~shift.drifting
        if shift is None or not moved.any():
            drift = steady_drift(rest, settings)
            return [self._drift(rest, drift, measured)] if drift is not None else []
        cut = measured.index(rest.episodes[shift.split])
        before, after = measured[:cut], measured[cut:]
        odd, usual = (after, before) if len(after) <= len(before) else (before, after)
        sign = 1.0 if odd is after else -1.0
        described = ", ".join(
            f"{rest.names[k]} by {self._signed(sign * float(shift.change[k]), rest.unit)}"
            for k in sorted(np.flatnonzero(moved), key=lambda k: -abs(float(shift.change[k])))
        )
        z = float(np.max(shift.z[moved]))
        return [
            self.finding(
                Severity.WARNING,
                "Some episodes start from a shifted rest pose",
                detail=f"In {episode_list(odd)} the arm rests, before it moves, at a pose shifted from where "
                f"the other {plural(len(usual), 'episode')} rest ({described}; medians, {number(z, 0)} "
                f"standard errors from episode-to-episode variation). The shift starts at episode {after[0]} "
                "and persists, which is what recalibrating the leader arm between sessions does: the same "
                "pose now reads differently. A changed starting habit looks the same. (Recalibrating only "
                "the follower does not show in the joint data.)",
                fix="if only the starting pose changed, nothing is wrong. If the arm was recalibrated, keep "
                "one calibration per dataset: re-record these episodes with the other calibration (restore "
                f"its files in {_CALIBRATION_FILES}), or delete them: "
                f"{delete_command(dataset.repo_id, dataset.path, odd)}",
                episodes=odd,
            )
        ]

    def _drift(self, rest: RestPoses, drift: Drift, measured: list[int]) -> Finding:
        described = ", ".join(
            f"{rest.names[k]} by {self._signed(float(drift.trend[k]), rest.unit)}"
            for k in sorted(np.flatnonzero(drift.drifting), key=lambda k: -abs(float(drift.trend[k])))
        )
        return self.finding(
            Severity.INFO,
            "The rest pose drifts across the recording",
            detail=f"From episode {measured[0]} to episode {measured[-1]} the pose the arm rests at before "
            f"it moves drifts gradually ({described}, along a straight line through the episodes, which fits "
            "them at least as well as a single step). Recalibrating makes a sudden step, so this is more "
            "likely a starting habit that changed slowly, or a servo horn slipping on its shaft.",
            fix="compare the first frames of the first and last episodes; if the arm stood in the same place "
            "but reads differently, tighten the slipping joint's horn screw and recalibrate before recording "
            "more.",
            episodes=[],
        )

    def _against(
        self,
        rest: RestPoses,
        reference: CalibrationFingerprint,
        settings: CalibrationConfig,
        robot_type: str | None,
    ) -> list[Finding]:
        if reference.robot_type and robot_type and not _same_robot(reference.robot_type, robot_type):
            return [
                self.finding(
                    Severity.INFO,
                    "The reference fingerprint is from another robot",
                    detail=f"The reference ({reference.source or 'unnamed'}) was recorded on a "
                    f"{reference.robot_type}, this dataset on a {robot_type}: their rest poses differ by "
                    "design, so they were not compared.",
                    fix="pass the fingerprint of a dataset recorded with this arm.",
                )
            ]
        shared = [(k, name, entry) for k, name in enumerate(rest.names) if (entry := reference.joint(name))]
        if not shared:
            return [
                self.finding(
                    Severity.INFO,
                    "The reference fingerprint has no joints in common with this dataset",
                    detail=f"The reference ({reference.source or 'unnamed'}) measured "
                    f"{', '.join(j.name for j in reference.joints)}; this dataset has "
                    f"{', '.join(rest.names)}.",
                    fix="pass the fingerprint of a dataset recorded with this arm.",
                )
            ]
        differing: dict[str, float] = {}
        episodes: set[int] = set()
        for k, name, entry in shared:
            values = rest.poses[:, k]
            finite = values[np.isfinite(values)]
            if not len(finite) or not np.isfinite(rest.limit[k]):
                continue
            change = float(np.median(finite)) - entry.rest
            floor = FLOOR * float(rest.limit[k])
            error = MEDIAN_SE * math.hypot(
                max(robust_spread(finite), floor) / math.sqrt(len(finite)),
                max(entry.spread, floor) / math.sqrt(entry.episodes),
            )
            if abs(change) > rest.limit[k] and abs(change) / error >= settings.min_z:
                differing[name] = change
                far = np.flatnonzero(np.abs(values - entry.rest) > rest.limit[k])
                episodes.update(rest.episodes[p] for p in far)
        if not differing:
            return []
        described = ", ".join(
            f"{name} by {self._signed(change, rest.unit)}"
            for name, change in sorted(differing.items(), key=lambda item: -abs(item[1]))
        )
        return [
            self.finding(
                Severity.WARNING,
                "The rest pose differs from the reference arm's",
                detail=f"Compared with the reference fingerprint ({reference.source or 'unnamed'}), the arm "
                f"rests before it moves at a shifted pose: {described} (medians over episodes; the tolerance "
                f"is {number(float(np.nanmin(rest.limit)), 1)}{rest.unit}). The arm was recalibrated since "
                "the reference was recorded, it is a different arm, or episodes start from another pose.",
                fix="if both datasets will train one policy, restore the reference's calibration files (in "
                f"{_CALIBRATION_FILES}) and re-record; otherwise train on them separately.",
                episodes=sorted(episodes),
            )
        ]

    def _signed(self, value: float, unit: str) -> str:
        """`+4.1°`, `−3°` or `0°`: rounded first, so a value that rounds to zero carries no sign."""
        text = number(value, 1)
        return f"{'' if text == '0' or text.startswith(chr(0x2212)) else '+'}{text}{unit}"


def _same_robot(first: str, second: str) -> bool:
    """Whether two `robot_type`s name the same arm.

    Any two SO-101 names (`so_follower`, `so101_follower`) match, and so does the same name in another case
    or with surrounding spaces.
    """
    if is_so101(first) and is_so101(second):
        return True
    return first.strip().lower() == second.strip().lower()
