# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write an in-memory dataset to disk as a LeRobotDataset v3, so the doctor (and LeRobot) can read it.

LeRobot's own writer (through `benchtop_core.compat.DatasetRecorder`) writes the data, so the folder is a
real LeRobot dataset. Two things it decides itself are then set to what the in-memory dataset says, because
they are what some planted problems change (`benchtop_data.broken`): the frame rate in `meta/info.json`
(LeRobot stamps frame *k* at *k* / fps) and the statistics in `meta/stats.json`. What LeRobot's writer cannot
express is refused: timestamps that are not evenly spaced, and camera frames (vision fixtures stay in memory).

A calibration reference (D17) and a coverage area (D11) are saved beside the data, in `meta/benchtop/`, and
`WrittenDataset.check_command` passes them to `benchtop data check`.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from benchtop_core.compat import DatasetRecorder, FeatureSpec
from benchtop_core.errors import BenchtopError
from benchtop_data.annotations import DatasetAnnotations
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE, DoctorDataset
from benchtop_data.synthetic import SUCCESS

__all__ = ["TASK", "WrittenDataset", "write_dataset"]

TASK: Final = "pick up the cube"
"""The language instruction stored with every frame."""

_WRITTEN: Final = (STATE, ACTION, ENVIRONMENT_STATE, SUCCESS)
_STEP_TOLERANCE: Final = 1e-4

type _Change = Callable[[dict[str, object]], dict[str, object]]


@dataclass(frozen=True, slots=True)
class WrittenDataset:
    """A dataset written to disk.

    Attributes:
        root: The dataset folder.
        annotations: The annotations file written beside the data (the coverage area for D11), or `None`.
        calibration_reference: The calibration fingerprint written beside the data (D17), or `None`.
    """

    root: Path
    annotations: Path | None = None
    calibration_reference: Path | None = None

    def check_command(self) -> str:
        """The `benchtop data check` command that examines it with what was written beside it."""
        parts = ["benchtop", "data", "check", str(self.root)]
        if self.annotations is not None:
            parts += ["--annotations", str(self.annotations)]
        if self.calibration_reference is not None:
            parts += ["--calibration-reference", str(self.calibration_reference)]
        return " ".join(parts)


def write_dataset(
    dataset: DoctorDataset,
    root: str | Path,
    *,
    repo_id: str | None = None,
    config: DoctorConfig | None = None,
    task: str = TASK,
) -> WrittenDataset:
    """Write a dataset's state, action, environment state and success labels with LeRobot's writer.

    Args:
        dataset: The dataset (e.g. `benchtop_data.broken.broken_dataset(...).dataset`).
        root: The folder to create; it must not exist yet, or be empty.
        repo_id: The LeRobot `repo_id` to store (default `local/<folder name>`).
        config: Doctor settings whose coverage area (D11) should travel with the data, as an annotations
            file's `workspace`.
        task: The language instruction stored with every frame (default `TASK`).

    Returns:
        Where everything was written.

    Raises:
        BenchtopError: If the dataset has camera frames or unevenly spaced timestamps (LeRobot's writer
            cannot store them), the folder is not empty, or LeRobot rejects the features.
    """
    folder = Path(root)
    if dataset.camera_names:
        raise BenchtopError(
            f"The dataset {dataset.source} has camera features ({', '.join(dataset.camera_names)}).",
            cause="this writer stores joint data only; camera fixtures (D13–D15) exist in memory only.",
            fix="choose problems that do not need video, or check the in-memory dataset with diagnose().",
        )
    rate = _frame_rate(dataset)
    features = {name: dataset.features[name] for name in _WRITTEN if name in dataset.features}
    specs = {name: (_bool_spec(spec) if name == SUCCESS else spec) for name, spec in features.items()}
    recorder_config = {"kind": "benchtop-data-fixture", "source": dataset.source}
    with DatasetRecorder.create(
        folder,
        repo_id=repo_id or f"local/{folder.name}",
        fps=rate,
        features=specs,
        config=recorder_config,
        robot_type=dataset.robot_type,
    ) as recorder:
        for episode in dataset.episodes:
            for row in range(episode.length):
                frame: dict[str, object] = {"task": task}
                for name in features:
                    values = episode.values[name][row]
                    frame[name] = values.astype(bool) if name == SUCCESS else values.astype(np.float32)
                recorder.add_frame(frame)
            recorder.save_episode({"episode_index": episode.index})
        recorder.close(complete=True)
    if not np.isclose(dataset.fps, rate):
        fps = int(dataset.fps) if float(dataset.fps).is_integer() else dataset.fps  # LeRobot stores an int
        _patch_json(folder / "meta" / "info.json", lambda info: info | {"fps": fps})
    if dataset.stats is not None:
        _patch_json(folder / "meta" / "stats.json", lambda stats: _merged_stats(stats, dataset))
    return WrittenDataset(
        root=folder,
        annotations=_write_annotations(folder, dataset, config),
        calibration_reference=_write_reference(folder, dataset),
    )


def _frame_rate(dataset: DoctorDataset) -> int:
    """The whole-number rate the timestamps advance at, which LeRobot's writer will reproduce."""
    stamps = [np.asarray(e.timestamp, np.float64) for e in dataset.episodes if e.timestamp is not None]
    steps = np.concatenate([np.diff(t) for t in stamps if len(t) > 1] or [np.zeros(0)])
    if not len(steps):
        return round(dataset.fps)
    step = float(np.median(steps))
    if step <= 0:
        raise BenchtopError(
            f"The dataset {dataset.source} has timestamps that do not advance (median step {step:.3g} s).",
            cause="frames share or reverse their timestamps, so there is no frame rate to write them at.",
            fix="give every episode increasing timestamps (frame k at k / fps), then write it again.",
        )
    rate = round(1.0 / step)
    if rate < 1:
        raise BenchtopError(
            f"The dataset {dataset.source} has frames {step:.3g} s apart, under 1 frame per second.",
            cause="LeRobot stores a whole number of frames per second, and this rounds to 0.",
            fix="resample the episodes to at least 1 fps (Benchtop records at 30), then write them again.",
        )
    if not np.allclose(steps, 1.0 / rate, atol=_STEP_TOLERANCE):
        raise BenchtopError(
            f"The dataset {dataset.source} has unevenly spaced timestamps.",
            cause="LeRobot's writer stamps frame k at k / fps, so gaps (dropped frames) cannot be written.",
            fix="check the in-memory dataset with diagnose() instead, or choose another problem.",
        )
    return rate


def _bool_spec(spec: FeatureSpec) -> FeatureSpec:
    return FeatureSpec(dtype="bool", shape=spec.shape, names=spec.names)


def _patch_json(path: Path, change: _Change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(change(data), indent=4) + "\n", encoding="utf-8")


def _merged_stats(stored: dict[str, object], dataset: DoctorDataset) -> dict[str, object]:
    """LeRobot's statistics, with each statistic the dataset carries replaced by the dataset's value."""
    merged = dict(stored)
    for feature, values in (dataset.stats or {}).items():
        entry = dict(merged.get(feature, {}))  # type: ignore[call-overload]
        entry.update({name: np.asarray(array).tolist() for name, array in values.items()})
        merged[feature] = entry
    return merged


def _write_annotations(folder: Path, dataset: DoctorDataset, config: DoctorConfig | None) -> Path | None:
    area = config.coverage.area if config is not None else None
    if area is None:
        return None
    path = folder / "meta" / "benchtop" / "annotations.json"
    labels = DatasetAnnotations(dataset=dataset.source, workspace=area)
    path.write_text(labels.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def _write_reference(folder: Path, dataset: DoctorDataset) -> Path | None:
    if dataset.calibration_reference is None:
        return None
    path = folder / "meta" / "benchtop" / "calibration-reference.json"
    path.write_text(dataset.calibration_reference.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
