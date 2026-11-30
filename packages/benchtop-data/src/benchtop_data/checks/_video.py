# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the vision checks (D13–D15) and the robust "what most episodes do" estimate."""

from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_data.dataset import DoctorDataset, EpisodeData
from benchtop_data.vision import CameraTrack

__all__ = ["NOT_READ", "camera_label", "densest_group", "level", "tracks", "video_skip_reason"]

type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]

NOT_READ: Final = (
    "camera frames were not read; load the dataset with video=True, e.g. diagnose(path, video=True)"
)


def video_skip_reason(dataset: DoctorDataset) -> str | None:
    """Why a vision check cannot run, or `None` when camera frames were measured."""
    if not dataset.camera_names:
        return "the dataset has no cameras"
    if not dataset.has_video:
        return NOT_READ
    return None


def camera_label(name: str) -> str:
    """A short name for a camera feature: `observation.images.front` → `front`."""
    return name.rsplit(".", 1)[-1] or name


def tracks(dataset: DoctorDataset, camera: str) -> list[tuple[EpisodeData, CameraTrack]]:
    """The episodes with measured frames of `camera`, with their track, in episode order."""
    return [(e, track) for e in dataset.episodes if (track := e.cameras.get(camera)) is not None]


def densest_group(distances: FloatArray, radius: float) -> BoolArray:
    """The members of the largest neighbourhood: what most items agree on, robust to a few odd ones.

    The centre is the item with the most others within `radius` (the earliest on a tie, so a dataset split
    evenly between two setups is judged against the one it started with); its neighbourhood is returned.

    Args:
        distances: Symmetric `(n, n)` matrix of pairwise distances.
        radius: Items closer than or as close as this are neighbours.

    Returns:
        A boolean mask over the items; empty for no items.
    """
    if not len(distances):
        return np.zeros(0, bool)
    near = distances <= radius
    centre = int(np.argmax(near.sum(axis=1)))
    return np.asarray(near[centre], bool)


def level(values: FloatArray, radius: float) -> float:
    """The value most items agree on: the median of the densest group of a 1-D sample (`nan` if empty)."""
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float("nan")
    group = densest_group(np.abs(finite[:, None] - finite[None, :]), radius)
    return float(np.median(finite[group]))
