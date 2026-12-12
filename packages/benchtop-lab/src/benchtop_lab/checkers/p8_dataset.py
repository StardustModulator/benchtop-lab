# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P8's real-dataset checks: `dataset_episodes` and `doctor_errors` (ADR-065 §4).

The doctor runs here as `benchtop data check` does with its defaults, without decoding videos, so an edited
report cannot hide an error. The camera checks (D13–D15) need `--video`, so the handed-in report adds its
errors: `doctor_errors` is the larger of the two counts. That report must describe the same episodes and
frames, run at the default thresholds, and, when the dataset has cameras, have run the camera checks.

A dataset whose Benchtop recording log names a simulator recorder (`benchtop demo`, `benchtop teleop`) is not
a real dataset. Deleting that log hides it; like every P8 file this is self-reported, and the instructor's
spot checks (the videos, the recording) are what make it trustworthy.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured
from benchtop_lab.checkers._p8_files import (
    DOCTOR_COMMAND,
    DOCTOR_REPORT,
    REAL_DATASET,
    first_error,
    read_text,
    resolved_inside,
    say,
)

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_data.dataset import DoctorDataset

__all__ = ["CAMERA_CHECKS", "SIMULATOR_RECORDERS", "measure_dataset"]

SIMULATOR_RECORDERS: Final = frozenset({"benchtop-demo", "benchtop-teleop"})
"""Recording-log kinds of Benchtop's simulator recorders: a dataset they wrote is not a real one."""
CAMERA_CHECKS: Final = ("D13", "D14", "D15")
"""The doctor's camera checks, which run only with `--video`."""
_RECORD: Final = "re-record it with `lerobot-record` as chapter 3 shows"


def _simulator_recorder(hand_in: Path, root: Path) -> str:
    """The simulator recorder a Benchtop recording log names, or ""."""
    from benchtop_lab.data.workspace import RECORDING_LOG  # noqa: PLC0415

    relative = (root / RECORDING_LOG).relative_to(hand_in).as_posix()
    try:
        data = json.loads(read_text(hand_in, relative))
    except (OSError, ValueError, RecursionError):
        return ""
    config = data.get("config") if isinstance(data, dict) else None
    kind = config.get("kind") if isinstance(config, dict) else None
    return kind if isinstance(kind, str) and kind in SIMULATOR_RECORDERS else ""


def _handed_report(hand_in: Path, dataset: DoctorDataset) -> tuple[int | None, str]:
    """Error count of the handed-in doctor report, or why it cannot be used for this dataset."""
    from benchtop_data import DoctorConfig, DoctorReport, Severity  # noqa: PLC0415
    from benchtop_data.scoring import CheckStatus  # noqa: PLC0415

    try:
        report = DoctorReport.model_validate_json(read_text(hand_in, DOCTOR_REPORT))
    except FileNotFoundError:
        return None, f"no `{DOCTOR_REPORT}`: run `{DOCTOR_COMMAND}`"
    except (OSError, ValueError) as error:
        return None, f"`{DOCTOR_REPORT}` cannot be used ({first_error(error)}); run `{DOCTOR_COMMAND}`"
    episodes = len(dataset.episodes)
    frames = sum(episode.length for episode in dataset.episodes)
    if (report.dataset.n_episodes, report.dataset.n_frames) != (episodes, frames):
        return None, (
            f"`{DOCTOR_REPORT}` describes {report.dataset.n_episodes} episodes and {report.dataset.n_frames} "
            f"frames, but `{REAL_DATASET}` holds {episodes} and {frames}: the dataset changed after the "
            f"report was written; run `{DOCTOR_COMMAND}` again"
        )
    if report.config != DoctorConfig():
        return None, (
            f"`{DOCTOR_REPORT}` was written with other thresholds than the doctor's defaults (`--config`); "
            f"run `{DOCTOR_COMMAND}` without --config"
        )
    statuses = {check.check_id: check.status for check in report.checks}
    has_cameras = any(spec.is_camera for spec in dataset.features.values())
    if has_cameras and all(
        statuses.get(check, CheckStatus.SKIPPED) is CheckStatus.SKIPPED for check in CAMERA_CHECKS
    ):
        return None, (
            f"`{DOCTOR_REPORT}` skipped the camera checks ({', '.join(CAMERA_CHECKS)}); run "
            f"`{DOCTOR_COMMAND}`, with --video"
        )
    return sum(finding.severity is Severity.ERROR for finding in report.findings), ""


def measure_dataset(hand_in: Path) -> tuple[Measured, Measured]:
    """Measure `dataset_episodes` and `doctor_errors` of the real dataset (see the module docstring)."""
    from benchtop_data import DoctorConfig, Severity, diagnose  # noqa: PLC0415
    from benchtop_data.dataset import load_dataset  # noqa: PLC0415

    ids = ("dataset_episodes", "doctor_errors")
    root = hand_in / REAL_DATASET
    why = ""
    if not root.is_dir():
        why = f"no dataset at `{REAL_DATASET}`: record it with `lerobot-record` (chapter 3)"
    elif resolved_inside(hand_in, root) is None:
        why = f"`{REAL_DATASET}` points outside your hand-in; put the dataset itself there"
    elif recorder := _simulator_recorder(hand_in, root):
        why = (
            f"`{REAL_DATASET}` was recorded in the simulator (its recording log names `{recorder}`); hand in "
            "the demonstrations `lerobot-record` made on your arm (the twin's dataset belongs in "
            "`outputs/sim-twin-dataset`)"
        )
    if why:
        return Measured(ids[0], None, why), Measured(ids[1], None, f"see `{ids[0]}`")
    try:
        dataset = load_dataset(root)
        report = diagnose(dataset, config=DoctorConfig())
    except BenchtopError as error:
        why = f"`{REAL_DATASET}` cannot be read as a LeRobot dataset: {say(error)} Next: {_RECORD}"
        return Measured(ids[0], None, why), Measured(ids[1], None, f"see `{ids[0]}`")
    episodes = len(dataset.episodes)
    frames = sum(episode.length for episode in dataset.episodes)
    counted = Measured(ids[0], float(episodes), f"{episodes} episodes ({frames} frames) in `{REAL_DATASET}`")
    rerun = [finding.check_id for finding in report.findings if finding.severity is Severity.ERROR]
    handed, why = _handed_report(hand_in, dataset)
    if handed is None:
        return counted, Measured(ids[1], None, why)
    named = f" ({', '.join(sorted(set(rerun)))})" if rerun else ""
    detail = (
        f"{len(rerun)} error-level findings{named} re-run here without videos, {handed} in "
        f"`{DOCTOR_REPORT}`; the grade uses the larger"
    )
    return counted, Measured(ids[1], float(max(len(rerun), handed)), detail)
