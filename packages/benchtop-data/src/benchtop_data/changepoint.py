# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Change-point statistics for D17: one persistent step, or a steady drift, in per-episode rest poses.

Pure functions on `RestPoses` (episodes in recording order, one row each). `largest_shift` finds the
least-absolute-deviation change point and its size in standard errors; `steady_drift` fits a Theil–Sen line
and tells a gradual drift from a recalibration's sudden step. ADR-026 records the thresholds and the seeded
null simulation that backs their false-positive rate.
"""

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_data.config import CalibrationConfig

__all__ = [
    "FLOOR",
    "MAD_TO_SD",
    "MEDIAN_SE",
    "Drift",
    "RestPoses",
    "Shift",
    "largest_shift",
    "robust_spread",
    "steady_drift",
]

type FloatArray = npt.NDArray[np.float64]

MAD_TO_SD: Final = 1.4826
"""Robust standard deviation per median absolute deviation (normal data)."""
MEDIAN_SE: Final = 1.2533
"""Standard error of a median over that of a mean (normal data)."""
FLOOR: Final = 0.05
"""Smallest spread assumed, as a fraction of the shift limit (about one SO-101 encoder step)."""
_AGREEMENT: Final = 0.9  # share of a side's episodes that must sit on its side of a shift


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


def robust_spread(values: FloatArray) -> float:
    """Robust standard deviation (1.4826 × the median absolute deviation) of a finite sample."""
    return MAD_TO_SD * float(np.median(np.abs(values - np.median(values)))) if len(values) else 0.0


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
    `FLOOR` × the joint's limit): around each side's own median, and between consecutive episodes, which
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
    successive = MAD_TO_SD * np.median(np.abs(np.diff(poses, axis=0)), axis=0) / math.sqrt(2)
    spread = np.maximum(MAD_TO_SD * np.median(np.abs(residuals), axis=0), successive)
    sigma = np.maximum(spread, FLOOR * scale)
    z = np.abs(change) / (MEDIAN_SE * sigma * math.sqrt(1 / split + 1 / (count - split)))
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
    `FLOOR` × the limit): the median and the mean absolute deviation around the line, and the spread between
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
        [
            max(robust_spread(residuals), MEDIAN_SE * float(np.mean(np.abs(residuals))))
            for _, residuals in fits
        ]
    )
    successive = np.array([robust_spread(np.diff(poses[:, k])) for k in range(poses.shape[1])]) / math.sqrt(2)
    sigma = np.maximum(np.maximum(spread, successive), FLOOR * scale)
    z = np.abs(trend) / (MEDIAN_SE * sigma / leverage * (count - 1))
    line_costs = np.array([np.abs(residuals).sum() for _, residuals in fits])
    drifting = (
        (np.abs(trend) > rest.limit)
        & (z >= settings.min_z)
        & (line_costs <= _step_costs(poses, settings.min_episodes))
    )
    return Drift(trend=trend, z=z, drifting=np.asarray(drifting, np.bool_)) if drifting.any() else None
