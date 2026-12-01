# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the vision checks (D13–D15) and the robust "what most episodes do" estimate."""

import re
from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import episode_list
from benchtop_data.config import CameraConfig
from benchtop_data.dataset import DoctorDataset, EpisodeData
from benchtop_data.vision import CameraTrack

__all__ = ["NOT_READ", "arm_mounted", "camera_label", "densest_group", "level", "tracks", "video_skip_reason"]

type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]

NOT_READ: Final = (
    "camera frames were not read; load the dataset with video=True, e.g. diagnose(path, video=True)"
)


def video_skip_reason(dataset: DoctorDataset) -> str | None:
    """Why a vision check cannot run, or `None` when camera frames were measured."""
    if not dataset.camera_names:
        return "the dataset has no cameras"
    if dataset.unmeasured:
        # A partial read would let D13–D15 pass on the episodes that were read, so they do not run at all.
        return (
            f"the camera frames of {episode_list(dataset.unmeasured)} could not be read: meta/episodes does "
            "not list each of them exactly once (see D1); restore meta/episodes/ from the original recording"
        )
    if not dataset.has_video:
        return NOT_READ
    return None


def camera_label(name: str) -> str:
    """A short name for a camera feature: `observation.images.front` → `front`."""
    return name.rsplit(".", 1)[-1] or name


def arm_mounted(camera: str, settings: CameraConfig) -> bool:
    """Whether a camera rides on the arm: a word of its name starts with one of `settings.arm_mounted`.

    Words are split at anything but letters and digits and at a capital after a lower-case letter, and
    matching ignores case, so `wrist`, `wristcam`, `cam_wrist` and `leftWrist` ride on the arm, and
    `secondhand` does not.

    Its view moves with the arm by design, so whatever follows the view (its pose, the brightness from one
    frame to the next, the sharpness of single frames, a still picture) says little about the camera itself.
    """
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", camera).lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(word.lower())}", name) for word in settings.arm_mounted)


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
