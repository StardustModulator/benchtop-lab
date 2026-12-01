# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D1 · Schema and features: required features, their types and names, and metadata that matches the data."""

from typing import Final, override

import numpy as np

from benchtop_data.checks._text import episode_list, plural
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.so101 import JOINT_NAMES, SO101_ROBOT_TYPES, is_so101

__all__ = ["SchemaCheck"]

_REQUIRED: Final = (STATE, ACTION)
_BOOKKEEPING: Final = ("timestamp", "frame_index", "episode_index")
_FLOAT_DTYPES: Final = frozenset({"float16", "float32", "float64"})


class SchemaCheck(Check):
    """D1: the features a policy needs exist, have the right type and, for an SO-101, the right names."""

    id = "D1"
    title = "Schema and features"
    catches = (
        "Missing observation.state or action, wrong names or types for so_follower, metadata that disagrees"
    )
    weight = 20

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        findings = [*self._format(dataset), *self._features(dataset), *self._robot(dataset)]
        findings += self._bookkeeping(dataset)
        findings += self._counts(dataset)
        findings += self._non_finite(dataset)
        return findings

    def _format(self, dataset: DoctorDataset) -> list[Finding]:
        if dataset.codebase_version.startswith("v3."):
            return []
        return [
            self.finding(
                Severity.ERROR,
                f"Unsupported dataset format {dataset.codebase_version}",
                detail="Benchtop Lab and LeRobot 0.7 read LeRobotDataset v3 (codebase_version v3.x).",
                fix="convert it: python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=<id>, or "
                "re-record it with lerobot 0.7.",
            )
        ]

    def _features(self, dataset: DoctorDataset) -> list[Finding]:
        findings = []
        for name in _REQUIRED:
            spec = dataset.features.get(name)
            if spec is None:
                findings.append(
                    self.finding(
                        Severity.ERROR,
                        f"Missing feature {name}",
                        detail=f"Policies read {STATE} and predict {ACTION}; this dataset has "
                        f"{', '.join(dataset.features) or 'no features'}.",
                        fix=f"record the robot's joint positions as {STATE} and the commands as {ACTION} "
                        "(lerobot-record does both).",
                    )
                )
        for name in (*_REQUIRED, ENVIRONMENT_STATE):
            spec = dataset.features.get(name)
            if spec is None:
                continue
            if spec.dtype not in _FLOAT_DTYPES or len(spec.shape) != 1:
                findings.append(
                    self.finding(
                        Severity.ERROR,
                        f"{name} is not a flat vector of floats",
                        detail=f"It is declared as {spec.dtype} with shape {list(spec.shape)}; policies "
                        "expect float32 with shape [n].",
                        fix=f"store {name} as float32 with shape [n] (one value per component).",
                    )
                )
        return findings

    def _robot(self, dataset: DoctorDataset) -> list[Finding]:
        if dataset.robot_type is None:
            return [
                self.finding(
                    Severity.WARNING,
                    "No robot_type in meta/info.json",
                    detail="Without it the doctor cannot tell an SO-101 dataset from another robot's, so the "
                    "joint name, range and unit checks do not run.",
                    fix='set "robot_type": "so_follower" in meta/info.json for SO-101 data.',
                )
            ]
        if not is_so101(dataset.robot_type):
            return [
                self.finding(
                    Severity.INFO,
                    f"Robot type {dataset.robot_type!r} is not an SO-101",
                    detail=f"SO-101 checks (joint names, ranges and units) look for robot_type "
                    f"{' or '.join(sorted(SO101_ROBOT_TYPES))}; the generic checks still run.",
                    fix="nothing to do if this is another robot.",
                )
            ]
        findings = []
        for name in _REQUIRED:
            spec = dataset.features.get(name)
            if spec is None:
                continue
            if spec.names is None:
                findings.append(
                    self.finding(
                        Severity.WARNING,
                        f"{name} has no joint names",
                        detail="The order of the six values cannot be verified.",
                        fix=f"declare names {list(JOINT_NAMES)} for {name} in meta/info.json.",
                    )
                )
            elif spec.names != JOINT_NAMES or spec.shape != (len(JOINT_NAMES),):
                order = " (same names, different order)" if sorted(spec.names) == sorted(JOINT_NAMES) else ""
                findings.append(
                    self.finding(
                        Severity.ERROR,
                        f"{name} does not have the SO-101 joint names{order}",
                        detail=f"Expected {list(JOINT_NAMES)}, found {list(spec.names)} "
                        f"(shape {list(spec.shape)}).",
                        fix="record with lerobot-record and robot.type=so101_follower, or reorder the "
                        "columns so the names match.",
                    )
                )
        return findings

    def _bookkeeping(self, dataset: DoctorDataset) -> list[Finding]:
        missing = [name for name in _BOOKKEEPING if name not in dataset.features]
        if not missing:
            return []
        return [
            self.finding(
                Severity.ERROR,
                f"Missing bookkeeping column{'s' if len(missing) > 1 else ''} {', '.join(missing)}",
                detail="LeRobot writes timestamp, frame_index and episode_index for every frame; without "
                "them frames cannot be put in order or matched to video.",
                fix="re-export the dataset with LeRobot's dataset tools instead of writing parquet by hand.",
            )
        ]

    def _counts(self, dataset: DoctorDataset) -> list[Finding]:
        if not dataset.episodes:
            return [
                self.finding(
                    Severity.ERROR,
                    "The dataset has no episodes",
                    detail="No frames were found in the data files.",
                    fix="record at least one episode, or check that data/ was copied with meta/.",
                )
            ]
        findings = []
        found_episodes, found_frames = len(dataset.episodes), dataset.n_frames
        if (found_episodes, found_frames) != (dataset.declared_episodes, dataset.declared_frames):
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "meta/info.json does not match the data files",
                    detail=f"It declares {plural(dataset.declared_episodes, 'episode')} and "
                    f"{plural(dataset.declared_frames, 'frame')}; the data files hold "
                    f"{plural(found_episodes, 'episode')} and {plural(found_frames, 'frame')}.",
                    fix="the copy is incomplete or was edited by hand: download or export it again.",
                )
            )
        mismatched = [e.index for e in dataset.episodes if e.declared_length not in {None, e.length}]
        unlisted = [e.index for e in dataset.episodes if e.declared_length is None]
        if mismatched:
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "Episode lengths in meta/episodes do not match the data",
                    detail="The recorded length differs from the frames found in "
                    f"{episode_list(mismatched)}.",
                    fix="the copy is incomplete or was edited by hand: download or export it again.",
                    episodes=mismatched,
                )
            )
        if unlisted:
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "Episodes missing from meta/episodes",
                    detail=f"Frames of {episode_list(unlisted)} have no entry in the episode metadata, so "
                    "LeRobot cannot load them.",
                    fix="the copy is incomplete or was edited by hand: download or export it again.",
                    episodes=unlisted,
                )
            )
        if dataset.duplicate_listings:
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "Episodes listed more than once in meta/episodes",
                    detail=f"The episode metadata has more than one row for "
                    f"{episode_list(dataset.duplicate_listings)}, "
                    "so LeRobot cannot tell which row locates their frames and videos.",
                    fix="the copy is incomplete or was edited by hand: download or export it again.",
                    episodes=list(dataset.duplicate_listings),
                )
            )
        return findings

    def _non_finite(self, dataset: DoctorDataset) -> list[Finding]:
        findings = []
        for name in ("timestamp", *_REQUIRED, ENVIRONMENT_STATE):
            bad = [
                e.index
                for e in dataset.episodes
                if (values := e.timestamp if name == "timestamp" else e.get(name)) is not None
                and not bool(np.isfinite(values).all())
            ]
            if bad:
                findings.append(
                    self.finding(
                        Severity.ERROR,
                        f"{name} contains NaN or infinite values",
                        detail=f"Non-finite values in {episode_list(bad)}; normalisation statistics and "
                        "training losses become NaN.",
                        fix="drop those episodes, or find the recording step that produced them (a sensor "
                        "read that failed).",
                        episodes=bad,
                    )
                )
        return findings
