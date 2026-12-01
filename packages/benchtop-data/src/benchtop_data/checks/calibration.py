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
arm is recalibrated (ADR-023).
"""

import math
from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_core.errors import BenchtopError
from benchtop_data.calibration import CalibrationFingerprint, JointRest
from benchtop_data.checks._components import Layout, component_span, layout
from benchtop_data.checks._text import delete_command, episode_list, number, plural
from benchtop_data.config import CalibrationConfig, DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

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

_MAD_TO_SD: Final = 1.4826
_MEDIAN_SE: Final = 1.2533  # standard error of a median over that of a mean (normal data)
_FLOOR: Final = 0.05  # smallest spread assumed, as a fraction of the shift limit (≈ one SO-101 encoder step)
_AGREEMENT: Final = 0.9  # share of a side's episodes that must sit on its side of a shift
_CALIBRATION_FILES: Final = "~/.cache/huggingface/lerobot/calibration"


@dataclass(frozen=True, slots=True)
class RestPoses:
    """Per-episode rest poses of a dataset's arm joints.

    Attributes:
        feature: The feature they were read from (`observation.state`, or `action` without a state).
        names: The arm joints' names.
        episodes: Episode indices, one per row of `poses`, in recording order.
        poses: `(episodes, joints)` rest poses; `nan` for an episode without frames.
        limit: Per joint, the shift that means a different calibration (in its units).
        unit: `°` for an SO-101, otherwise empty (units unknown).
    """

    feature: str
    names: tuple[str, ...]
    episodes: tuple[int, ...]
    poses: FloatArray
    limit: FloatArray
    unit: str


@dataclass(frozen=True, slots=True)
class Shift:
    """The most likely persistent shift of the rest poses within a dataset.

    Attributes:
        split: Position (in `RestPoses.episodes`) of the first episode after the shift.
        change: Per joint, the median after minus the median before.
        z: Per joint, `change` in standard errors.
        moved: Per joint, whether it moved by more than its limit with every episode on its side of the split
            (at most one in ten excepted).
        drifting: Per joint, whether a straight line through the episodes fits them at least as well as the
            step does (summed absolute deviations): a gradual drift, not a recalibration's sudden step.
    """

    split: int
    change: FloatArray
    z: FloatArray
    moved: npt.NDArray[np.bool_]
    drifting: npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class Drift:
    """A gradual change of the rest poses over the recording (episodes in recording order).

    Attributes:
        trend: Per joint, how far the straight line through the episodes (Theil–Sen) moves from the first
            measured episode to the last.
        z: Per joint, `trend` in standard errors (from the spread around the line).
        drifting: Per joint, a trend beyond the joint's limit, at least `min_z` standard errors, that the line
            fits at least as well as any single step.
    """

    trend: FloatArray
    z: FloatArray
    drifting: npt.NDArray[np.bool_]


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
    """The median pose over the frames before any joint leaves its first value by more than `tolerance`."""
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


def _spread(values: FloatArray) -> float:
    """Robust standard deviation (1.4826 × the median absolute deviation) of a finite sample."""
    return _MAD_TO_SD * float(np.median(np.abs(values - np.median(values)))) if len(values) else 0.0


def _consistent(before: FloatArray, after: FloatArray) -> npt.NDArray[np.bool_]:
    """Per joint: on each side, `_AGREEMENT` of the episodes are closer to their own side's median."""
    centre_before, centre_after = np.median(before, axis=0), np.median(after, axis=0)
    own_before = np.abs(before - centre_before) < np.abs(before - centre_after)
    own_after = np.abs(after - centre_after) < np.abs(after - centre_before)
    return np.asarray(
        (own_before.mean(axis=0) >= _AGREEMENT) & (own_after.mean(axis=0) >= _AGREEMENT), np.bool_
    )


def _line(values: FloatArray) -> tuple[float, FloatArray]:
    """Theil–Sen line through values at positions 0, 1, …: its slope and the residuals around it."""
    positions = np.arange(len(values), dtype=np.float64)
    first, second = np.triu_indices(len(values), 1)
    slope = float(np.median((values[second] - values[first]) / (positions[second] - positions[first])))
    residuals = values - slope * positions
    return slope, residuals - np.median(residuals)


def _step_costs(poses: FloatArray, minimum: int) -> FloatArray:
    """Per joint, the smallest summed absolute deviation from a single step (split at `minimum` or later)."""
    costs = np.array(
        [
            np.abs(poses[:split] - np.median(poses[:split], axis=0)).sum(axis=0)
            + np.abs(poses[split:] - np.median(poses[split:], axis=0)).sum(axis=0)
            for split in range(minimum, len(poses) - minimum + 1)
        ],
    )
    return np.asarray(costs.min(axis=0), np.float64)


def largest_shift(rest: RestPoses, settings: CalibrationConfig) -> Shift | None:
    """Where the episodes' rest poses (in recording order) most likely change, and by how much.

    The split is the one, among those leaving at least `settings.min_episodes` measured episodes on each
    side, that minimises the absolute deviations of every episode from its side's median (each joint measured
    in units of its limit): the least-absolute-deviation change point. At that split each joint's change is
    the difference of the two medians. Its standard error uses the larger of two spreads (each at least
    `_FLOOR` × the joint's limit): around each side's own median, and between consecutive episodes, which
    stays stable when a side has few episodes.

    Args:
        rest: The rest poses.
        settings: D17's thresholds.

    Returns:
        The split, or `None` when there are too few episodes or no joint moves consistently by more than its
        limit there.
    """
    poses = rest.poses[np.isfinite(rest.poses).all(axis=1)]
    count, minimum = len(poses), settings.min_episodes
    if count < 2 * minimum:
        return None
    scale = np.nan_to_num(rest.limit, nan=np.inf)
    costs = [
        float(
            np.sum(
                (
                    np.abs(poses[:split] - np.median(poses[:split], axis=0)).sum(axis=0)
                    + np.abs(poses[split:] - np.median(poses[split:], axis=0)).sum(axis=0)
                )
                / scale
            )
        )
        for split in range(minimum, count - minimum + 1)
    ]
    split = minimum + int(np.argmin(costs))
    before, after = poses[:split], poses[split:]
    change = np.median(after, axis=0) - np.median(before, axis=0)
    residuals = np.concatenate([before - np.median(before, axis=0), after - np.median(after, axis=0)])
    # the spread around each side's median is unstable with few episodes; consecutive differences (one of
    # which straddles the shift) give a second, split-free estimate, and the larger of the two is used
    successive = _MAD_TO_SD * np.median(np.abs(np.diff(poses, axis=0)), axis=0) / math.sqrt(2)
    spread = np.maximum(_MAD_TO_SD * np.median(np.abs(residuals), axis=0), successive)
    sigma = np.maximum(spread, _FLOOR * scale)
    z = np.abs(change) / (_MEDIAN_SE * sigma * math.sqrt(1 / split + 1 / (count - split)))
    moved = (np.abs(change) > rest.limit) & _consistent(before, after)
    if not moved.any():
        return None
    line_costs = np.array([np.abs(_line(poses[:, k])[1]).sum() for k in range(poses.shape[1])])
    drifting = np.asarray(line_costs <= np.abs(residuals).sum(axis=0), np.bool_)
    position = int(np.flatnonzero(np.isfinite(rest.poses).all(axis=1))[split])
    return Shift(split=position, change=change, z=z, moved=moved, drifting=drifting)


def steady_drift(rest: RestPoses, settings: CalibrationConfig) -> Drift | None:
    """Whether the rest poses creep steadily over the recording rather than step.

    Per joint, a Theil–Sen line through the measured episodes in recording order. Its total rise is judged
    against the joint's limit and against its standard error, from the largest of three spreads (at least
    `_FLOOR` × the limit): the median and the mean absolute deviation around the line, and the spread between
    consecutive episodes. A joint drifts when the rise exceeds the limit, stands `settings.min_z` standard
    errors clear, and the line fits the episodes at least as well as the best single step does.

    Args:
        rest: The rest poses.
        settings: D17's thresholds.

    Returns:
        The drift, or `None` when there are too few episodes or no joint drifts.
    """
    poses = rest.poses[np.isfinite(rest.poses).all(axis=1)]
    count = len(poses)
    if count < 2 * settings.min_episodes:
        return None
    scale = np.nan_to_num(rest.limit, nan=np.inf)
    positions = np.arange(count, dtype=np.float64)
    leverage = math.sqrt(float(np.sum((positions - positions.mean()) ** 2)))
    fits = [_line(poses[:, k]) for k in range(poses.shape[1])]
    trend = np.array([slope * (count - 1) for slope, _ in fits])
    # the median absolute deviation around the line is unstable with few episodes (a seeded null simulation
    # flags 5% of 10-episode datasets on it alone), so the mean absolute deviation and the spread of
    # consecutive differences (which a steady trend does not inflate) are estimated too, and the largest used
    spread = np.array(
        [max(_spread(residuals), _MEDIAN_SE * float(np.mean(np.abs(residuals)))) for _, residuals in fits]
    )
    successive = np.array([_spread(np.diff(poses[:, k])) for k in range(poses.shape[1])]) / math.sqrt(2)
    sigma = np.maximum(np.maximum(spread, successive), _FLOOR * scale)
    z = np.abs(trend) / (_MEDIAN_SE * sigma / leverage * (count - 1))
    line_costs = np.array([np.abs(residuals).sum() for _, residuals in fits])
    drifting = (
        (np.abs(trend) > rest.limit)
        & (z >= settings.min_z)
        & (line_costs <= _step_costs(poses, settings.min_episodes))
    )
    return Drift(trend=trend, z=z, drifting=np.asarray(drifting, np.bool_)) if drifting.any() else None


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
                        name=name, rest=float(np.median(values)), spread=_spread(values), episodes=len(values)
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
            findings.extend(self._against(measured, dataset.calibration_reference, config.calibration))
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
                detail=f"In {episode_list(odd)} the arm rests, before it moves, at a pose shifted from the "
                f"other {plural(len(usual), 'episode')}' ({described}; medians, {number(z, 0)} standard "
                f"errors from episode-to-episode variation). The shift starts at episode {after[0]} and "
                "persists, which is what recalibrating the leader arm between sessions does: the same pose "
                "now reads differently. A changed starting habit looks the same.",
                fix="if the arm was recalibrated, keep one calibration per dataset: re-record these episodes "
                f"with the other calibration (restore its files in {_CALIBRATION_FILES}), or delete them: "
                f"{delete_command(dataset.repo_id, dataset.path, odd)}. If only the starting pose changed, "
                "nothing is wrong.",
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
        self, rest: RestPoses, reference: CalibrationFingerprint, settings: CalibrationConfig
    ) -> list[Finding]:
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
            floor = _FLOOR * float(rest.limit[k])
            error = _MEDIAN_SE * math.hypot(
                max(_spread(finite), floor) / math.sqrt(len(finite)),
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
