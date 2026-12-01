# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor's in-memory view of a dataset: metadata plus every episode's numeric columns as NumPy arrays.

Checks are pure functions of a `DoctorDataset`, so tests build good and broken datasets directly in memory.
`load_dataset` reads a real LeRobot dataset through `benchtop_core.compat` (read-only) into the same shape.
"""

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from benchtop_core.compat import DatasetView, FeatureSpec, open_dataset
from benchtop_core.errors import BenchtopError
from benchtop_data.annotations import DatasetAnnotations, load_annotations
from benchtop_data.calibration import CalibrationFingerprint, load_fingerprint
from benchtop_data.models import DatasetSummary, FeatureSummary
from benchtop_data.vision import CameraTrack, measure_frames

__all__ = [
    "ACTION",
    "ENVIRONMENT_STATE",
    "INDEX_COLUMNS",
    "STATE",
    "DoctorDataset",
    "EpisodeData",
    "from_view",
    "load_dataset",
    "measure_video",
]

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]

STATE: Final = "observation.state"
ACTION: Final = "action"
ENVIRONMENT_STATE: Final = "observation.environment_state"
INDEX_COLUMNS: Final[tuple[str, ...]] = ("timestamp", "frame_index", "episode_index", "index", "task_index")
"""Bookkeeping columns LeRobot writes for every frame."""

_NUMERIC_KINDS: Final = frozenset("biuf")


@dataclass(frozen=True, slots=True)
class EpisodeData:
    """The rows of one episode, in recording order.

    Attributes:
        index: The episode's `episode_index`.
        declared_length: The length recorded in `meta/episodes`, or `None` when the metadata has no entry.
        timestamp: Seconds since the episode started, one per row, or `None` without a `timestamp` column.
        frame_index: Row number within the episode as recorded, or `None` without a `frame_index` column.
        values: Numeric feature name → `float64` array of shape `(rows, components)`; scalar features have
            one component.
        cameras: Camera feature name → what was measured on its frames (`benchtop_data.vision`); empty unless
            the dataset was loaded with `video=True`.
    """

    index: int
    declared_length: int | None
    timestamp: FloatArray | None
    frame_index: IntArray | None
    values: Mapping[str, FloatArray] = field(default_factory=dict)
    cameras: Mapping[str, CameraTrack] = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Number of rows actually present."""
        if self.timestamp is not None:
            return len(self.timestamp)
        if self.frame_index is not None:
            return len(self.frame_index)
        return max((len(array) for array in self.values.values()), default=0)

    def get(self, name: str) -> FloatArray | None:
        """Return one feature's `(rows, components)` array, or `None` if the dataset does not have it."""
        return self.values.get(name)


@dataclass(frozen=True, slots=True)
class DoctorDataset:
    """Everything the checks look at.

    Attributes:
        source: The folder or Hub id the dataset came from (or a label for an in-memory dataset).
        repo_id: Hub repository id, or `None` for a local folder.
        path: Local folder, or `None` for a Hub dataset.
        codebase_version: LeRobotDataset format version from `meta/info.json`, e.g. `v3.0`.
        fps: Frame rate recorded in the metadata.
        robot_type: `robot_type` from the metadata, or `None` when missing.
        features: Feature name → specification, as declared in `meta/info.json`.
        declared_episodes: `total_episodes` from the metadata.
        declared_frames: `total_frames` from the metadata.
        episodes: The episodes found in the data files, ordered by episode index.
        annotations: Labels a person added after recording (e.g. which episodes succeeded), or `None`.
        stats: `meta/stats.json` as LeRobot loaded it (feature → statistic → array; empty when the file is
            missing), or `None` when unknown (an in-memory dataset built without it).
        calibration_reference: The joint-offset signature of a reference dataset recorded with the same arm
            (D17), or `None`.
        unmeasured: Episodes whose camera frames were asked for (`video=True`) but could not be read, because
            `meta/episodes` does not list each of them exactly once (see D1). D13–D15 are then skipped.
        duplicate_listings: Episode indices that `meta/episodes` lists more than once, ascending (D1 reports
            them).
    """

    source: str
    repo_id: str | None
    path: str | None
    codebase_version: str
    fps: float
    robot_type: str | None
    features: Mapping[str, FeatureSpec]
    declared_episodes: int
    declared_frames: int
    episodes: tuple[EpisodeData, ...]
    annotations: DatasetAnnotations | None = None
    stats: Mapping[str, Mapping[str, npt.NDArray[np.float64]]] | None = None
    calibration_reference: CalibrationFingerprint | None = None
    unmeasured: tuple[int, ...] = ()
    duplicate_listings: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.fps):
            msg = f"fps must be a finite number of frames per second, got {self.fps} (from {self.source})"
            raise ValueError(msg)

    @property
    def n_frames(self) -> int:
        """Number of rows found in the data files."""
        return sum(episode.length for episode in self.episodes)

    def has(self, *names: str) -> bool:
        """Whether every named feature is declared and loaded for every episode."""
        return all(
            name in self.features and all(episode.get(name) is not None for episode in self.episodes)
            for name in names
        )

    @property
    def camera_names(self) -> tuple[str, ...]:
        """Names of the declared camera features, in column order."""
        return tuple(name for name, spec in self.features.items() if spec.is_camera)

    @property
    def has_video(self) -> bool:
        """Whether camera frames were measured for at least one episode."""
        return any(episode.cameras for episode in self.episodes)

    def summary(self) -> DatasetSummary:
        """Describe the dataset for a report."""
        return DatasetSummary(
            repo_id=self.repo_id,
            path=self.path,
            codebase_version=self.codebase_version,
            fps=self.fps,
            robot_type=self.robot_type,
            n_episodes=len(self.episodes),
            n_frames=self.n_frames,
            features=tuple(
                FeatureSummary(name=name, dtype=spec.dtype, shape=spec.shape, names=spec.names)
                for name, spec in self.features.items()
            ),
        )


def load_dataset(
    repo_or_path: str | Path,
    *,
    revision: str | None = None,
    annotations: str | Path | DatasetAnnotations | None = None,
    video: bool = False,
    calibration_reference: str | Path | CalibrationFingerprint | None = None,
) -> DoctorDataset:
    """Read a LeRobot dataset (local folder or Hub id) for the doctor. Nothing is written to it.

    By default only metadata, statistics and the numeric columns are read; camera frames and videos are not
    downloaded, and the vision checks (D13–D15) are skipped.

    Args:
        repo_or_path: A dataset folder (containing `meta/info.json`) or a Hub dataset id.
        revision: Hub branch, tag or commit; defaults to the dataset's `v3.0` tag.
        annotations: An annotations file (see `benchtop_data.annotations`) or already loaded annotations.
        video: Also decode every camera's frames and measure them (`benchtop_data.vision`) for D13–D15. This
            downloads a Hub dataset's videos and takes about as long as playing them at a few hundred fps.
        calibration_reference: A calibration fingerprint file of the same arm (see
            `benchtop_data.calibration`) or a loaded fingerprint, for D17.

    Returns:
        The dataset, grouped into episodes.

    Raises:
        BenchtopError: If the dataset cannot be opened or read (see `benchtop_core.compat.open_dataset`), its
            videos cannot be decoded, or the annotations or fingerprint file is unreadable or invalid.
    """
    labels = load_annotations(annotations) if isinstance(annotations, str | Path) else annotations
    reference = (
        load_fingerprint(calibration_reference)
        if isinstance(calibration_reference, str | Path)
        else calibration_reference
    )
    view = open_dataset(repo_or_path, revision=revision)
    dataset = from_view(view)
    if video:
        dataset = measure_video(view, dataset)
    return replace(dataset, annotations=labels, calibration_reference=reference)


def measure_video(view: DatasetView, dataset: DoctorDataset) -> DoctorDataset:
    """Decode and measure every camera's frames of every episode that the metadata lists in its place.

    `DatasetView.camera_frames` takes an episode's position among the episodes `meta/episodes` lists (and
    finds its row there by `episode_index`, in any row order), so each episode is measured at the position
    of the one metadata row with its index, even after a gap in the indices. An episode that `meta/episodes`
    does not list, or lists more than once (D1 reports both), stays without frames
    (`DoctorDataset.unmeasured`) rather than being given another episode's frames.

    Args:
        view: The open dataset.
        dataset: The dataset read from it (by `from_view`).

    Returns:
        The dataset with a `CameraTrack` per camera on each episode.

    Raises:
        BenchtopError: If a video cannot be found or decoded.
    """
    listed = Counter(info.index for info in view.episodes)
    position = {info.index: at for at, info in enumerate(view.episodes) if listed[info.index] == 1}
    episodes = []
    unmeasured = []
    for episode in dataset.episodes:
        if not view.camera_keys:
            episodes.append(episode)
            continue
        if episode.index not in position:
            unmeasured.append(episode.index)
            episodes.append(episode)
            continue
        cameras = {}
        for camera in view.camera_keys:
            try:
                cameras[camera] = measure_frames(view.camera_frames(position[episode.index], camera))
            except ValueError as error:  # no frames, or frames of changing size
                raise BenchtopError(
                    f"Cannot measure the {camera} frames of episode {episode.index} in {view.source}.",
                    cause=str(error),
                    fix="check the video files under videos/, or diagnose without video=True.",
                ) from error
        episodes.append(replace(episode, cameras=MappingProxyType(cameras)))
    return replace(dataset, episodes=tuple(episodes), unmeasured=tuple(unmeasured))


def from_view(view: DatasetView) -> DoctorDataset:
    """Group a `DatasetView`'s numeric columns into episodes.

    Rows are grouped by their `episode_index` column (not by the ranges in `meta/episodes`), so a dataset
    whose metadata disagrees with its data is diagnosed rather than misread.

    Args:
        view: An open dataset.

    Returns:
        The dataset, grouped into episodes.
    """
    numeric = [
        name
        for name, spec in view.features.items()
        if not spec.is_camera and np.dtype(_numpy_dtype(spec.dtype)).kind in _NUMERIC_KINDS
    ]
    columns = view.columns(numeric)
    total = max((len(array) for array in columns.values()), default=0)
    episode_column = columns.get("episode_index")
    episode_of_row = (
        np.zeros(total, np.int64) if episode_column is None else np.asarray(episode_column, np.int64).ravel()
    )
    position = np.asarray(columns["index"]).ravel() if "index" in columns else np.arange(total)
    order = np.lexsort((position, episode_of_row))  # by episode, then by dataset index; one sort in all
    starts = np.flatnonzero(np.diff(episode_of_row[order])) + 1
    declared = {episode.index: episode.length for episode in view.episodes}
    listed = Counter(episode.index for episode in view.episodes)
    episodes = []
    for rows in np.split(order, starts) if total else []:
        index = int(episode_of_row[rows[0]])
        episodes.append(_episode(index, declared.get(index), columns, rows))
    local = view.root is not None
    return DoctorDataset(
        source=view.source,
        repo_id=None if local else view.source,
        path=str(view.root) if local else None,
        codebase_version=view.info.codebase_version,
        fps=float(view.info.fps),
        robot_type=view.info.robot_type,
        features=view.features,
        declared_episodes=view.info.total_episodes,
        declared_frames=view.info.total_frames,
        episodes=tuple(episodes),
        duplicate_listings=tuple(sorted(index for index, count in listed.items() if count > 1)),
        stats=MappingProxyType(
            {
                name: MappingProxyType({key: np.asarray(value, np.float64) for key, value in values.items()})
                for name, values in view.stats.items()
            }
        ),
    )


def _numpy_dtype(dtype: str) -> str:
    try:
        return np.dtype(dtype).str
    except TypeError:
        return "O"  # `string`, `image`, ... are not numeric


def _episode(
    index: int, declared: int | None, columns: Mapping[str, npt.NDArray[Any]], rows: npt.NDArray[np.intp]
) -> EpisodeData:
    values: dict[str, FloatArray] = {}
    for name, column in columns.items():
        if name in INDEX_COLUMNS:
            continue
        array = np.asarray(column[rows], np.float64)
        values[name] = array.reshape(len(rows), -1)
    timestamp = columns.get("timestamp")
    frame_index = columns.get("frame_index")
    return EpisodeData(
        index=index,
        declared_length=declared,
        timestamp=None if timestamp is None else np.asarray(timestamp[rows], np.float64).ravel(),
        frame_index=None if frame_index is None else np.asarray(frame_index[rows], np.int64).ravel(),
        values=MappingProxyType(values),
    )
