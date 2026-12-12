# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A synthetic P8 hand-in for the tests of `projects/p8_real_arm`, built from the files Benchtop's own tools
write (no SO-101 is available, D5).

Each file has the format its tool writes and passes that format's own validation: a calibration check report
whose statistics follow from its poses, a real evaluation log built through `new_log` and `with_trial` (so it
follows its plan), datasets written by Benchtop's dataset writer, the doctor's own report, the zone heatmap
from `zone_heatmap`, and a `benchtop grade` result of P4's nominal suite. Only the readings are made up.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

PROJECT: Final = Path(__file__).resolve().parents[2] / "projects" / "p8_real_arm"
P4_RUBRIC: Final = PROJECT.parent / "p4_seeing_is_believing" / "rubric.yaml"
SHA: Final = "5e" * 32
FOLLOWER: Final = "p8_follower"
START: Final = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
REAL_EPISODES: Final = 54
REAL_SUCCESSES: Final = 14
"""14 of 20 real trials succeed (lower bound 0.48), the example the solution's reflections discuss."""
SIM_SUCCESSES: Final = 71
"""71 of P4's 100 nominal seeds for the twin's policy, the example the solution's reflections discuss."""
FAILED_ZONES: Final = ("C1", "C3", "A3")
"""Where the example's six failures fall (two each), so the zone map has a pattern to discuss."""


def _joints(*values: float) -> dict[str, float]:
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    return dict(zip(names, values, strict=True))


def calib_report(
    *, worst: float = 2.4, rehearsal: bool = False, degrees: float = 3.0, follower: str = FOLLOWER
) -> dict[str, Any]:
    """A calibration check report as `benchtop real calib-check` writes it; `worst` is the elbow's offset."""
    from benchtop_real.calib import ArmRecord, CalibCheckReport, Thresholds, analysis

    leader = _joints(0, 0, 0, 0, 0, 50)
    poses = [
        analysis.capture(
            index=k,
            name=f"pose{k}",
            target=leader,
            follower=[_joints(0.8, -0.5, worst * share, 1.1, 0.3, 52)],
            leader=[leader],
            attempts=1,
        )
        for k, share in enumerate((1.0, 0.5, 0.25), start=1)
    ]
    thresholds = Thresholds(degrees=degrees)
    results = analysis.joint_results(poses, thresholds)
    port = "rehearsal" if rehearsal else "/dev/ttyACM0"
    report = CalibCheckReport(
        created=START,
        generator="0.1.0",
        mode="passive",
        rehearsal=rehearsal,
        follower=ArmRecord(
            role="follower",
            port=port,
            id=follower,
            calibration_file=f"{follower}.json",
            calibration_sha256=SHA,
        ),
        leader=ArmRecord(
            role="leader",
            port=port,
            id="p8_leader",
            calibration_file="p8_leader.json",
            calibration_sha256=SHA,
        ),
        thresholds=thresholds,
        samples_per_pose=15,
        poses=poses,
        joints=results,
        verdict=analysis.verdict(results),
        notes=analysis.notes(poses, results),
    )
    data: dict[str, Any] = json.loads(report.model_dump_json())
    return data


def eval_log(*, successes: int = REAL_SUCCESSES, trials: int | None = None, sha: str | None = SHA) -> Any:
    """A real evaluation log built the way `benchtop real eval` builds it, every trial filmed."""
    from benchtop_real.evaluation import RobotRecord, Trial, new_log

    robot = RobotRecord(id=FOLLOWER, calibration_sha256=sha, calib_check="pass" if sha else None)
    log = new_log(robot=robot, task="pick_place: red cube into the box", policy="real-act", created=START)
    planned = log.protocol.schedule[: trials if trials is not None else len(log.protocol.schedule)]
    failures = Counter[str]()
    wins = 0
    for index, zone in enumerate(planned, start=1):
        fail = wins >= successes or (zone in FAILED_ZONES and failures[zone] < 2)
        if fail:
            failures[zone] += 1
        else:
            wins += 1
        log = log.with_trial(
            Trial(
                index=index,
                zone=zone,
                outcome="failure" if fail else "success",
                failure_category="missed_grasp" if fail else None,
                video=f"videos/trial-{index:02d}.mp4",
                recorded=START + timedelta(minutes=3 * index),
            )
        )
    return log


def sim_results(*, successes: int = SIM_SUCCESSES, episodes: int = 100, **policy: Any) -> dict[str, Any]:
    """A `benchtop grade` result of P4 with `act_vision` on the nominal suite, as JSON data."""
    from benchtop_core.fingerprint import EnvironmentFingerprint
    from benchtop_core.stats import wilson_interval
    from benchtop_grade.documents import file_sha256, load_rubric
    from benchtop_grade.episode import suite_seeds
    from benchtop_grade.grading import seed_list_sha256, task_versions
    from benchtop_grade.models import (
        EpisodeRecord,
        PolicyRecord,
        Results,
        StageCount,
        SuiteResult,
    )
    from benchtop_grade.scoring import Submission, evaluate_grade

    rubric = load_rubric(P4_RUBRIC)
    seeds = suite_seeds("exam", "pick_place", episodes, rubric.salt)
    records = [
        EpisodeRecord(seed=seed, success=True, stage_reached="release", steps=200)
        if k < successes
        else EpisodeRecord(
            seed=seed, success=False, stage_reached="grasp", steps=450, failure_category="missed_grasp"
        )
        for k, seed in enumerate(seeds)
    ]
    interval = wilson_interval(successes, episodes)
    stages = ("reach", "grasp", "transport", "place", "release")
    suite = SuiteResult(
        suite_id="nominal",
        task="pick_place",
        split="exam",
        n=episodes,
        successes=successes,
        rate=successes / episodes,
        lb95=interval.low,
        ub95=interval.high,
        stage_funnel=[
            StageCount(stage=stage, entered=episodes if k < 2 else successes)
            for k, stage in enumerate(stages)
        ],
        taxonomy_counts={"missed_grasp": episodes - successes} if successes < episodes else {},
        episodes=records,
    )
    fields: dict[str, Any] = {
        "id": "act_vision",
        "kind": "lerobot_checkpoint",
        "ref": "outputs/train/sim-act/checkpoints/last/pretrained_model",
        "checkpoint_sha256": "c4" * 32,
        "suites": [suite],
    } | policy
    record = PolicyRecord.model_validate(fields)
    results = Results(
        project="p4_seeing_is_believing",
        rubric_sha256=file_sha256(P4_RUBRIC),
        created_at_utc=START,
        benchtop_version="0.1.0",
        sim_version="0.1.0",
        task_versions=task_versions(["pick_place"]),
        exam_salt=rubric.salt,
        seed_list_sha256=seed_list_sha256([suite]),
        official=False,
        fingerprint=EnvironmentFingerprint(
            os="Linux",
            os_release="6.12",
            machine="x86_64",
            python="3.12.8",
            python_implementation="CPython",
            cpu="",
            cpu_count=8,
            ram_gb=16.0,
            torch_device="cpu",
            gpu=None,
            mujoco_gl="egl",
            packages={},
            git_commit=None,
        ),
        policies=[record],
        grade=evaluate_grade(rubric, [record], Submission()),
    )
    data: dict[str, Any] = json.loads(results.model_dump_json())
    return data


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data.model_dump_json(indent=2) if hasattr(data, "model_dump_json") else json.dumps(data, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def video_bytes(index: int, size: int = 2048) -> bytes:
    """A stand-in for a trial's phone video: an MP4 header (`ftyp`), then padding, unique per trial."""
    head = b"\x00\x00\x00\x18ftypmp42" + index.to_bytes(2, "big")
    return head + bytes(size - len(head))


def write_log(hand_in: Path, log: Any, *, videos: bool = True) -> None:
    """Save a log, its zone heatmap and (unless `videos` is false) a small file at every video path."""
    from benchtop_real.evaluation import zone_heatmap

    folder = hand_in / "outputs" / "real-eval"
    write_json(folder / "real-eval.json", log)
    (folder / "zone-heatmap.svg").write_text(zone_heatmap(log), encoding="utf-8")
    if videos:
        for trial in log.trials:
            path = folder / trial.video
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(video_bytes(trial.index))


def write_real_dataset(hand_in: Path, episodes: int = REAL_EPISODES) -> None:
    """A clean real dataset and the doctor's report on it, as chapter 3 hands them in."""
    from benchtop_data import DoctorConfig, diagnose
    from benchtop_data.dataset import load_dataset
    from benchtop_data.synthetic import synthetic_dataset
    from benchtop_data.writer import write_dataset

    root = write_dataset(synthetic_dataset(episodes, seed=8), hand_in / "outputs" / "real-dataset").root
    report = diagnose(load_dataset(root), config=DoctorConfig())
    write_json(hand_in / "outputs" / "real-dataset-doctor" / "doctor-report.json", report)


def build(folder: Path) -> Path:
    """A complete hand-in at `folder` that earns Distinction with the solution's reflections."""
    from benchtop_data.synthetic import synthetic_dataset
    from benchtop_data.writer import write_dataset

    outputs = folder / "outputs"
    write_json(outputs / "calib-check" / "calib-check.json", calib_report())
    write_real_dataset(folder)
    write_log(folder, eval_log())
    write_dataset(synthetic_dataset(6, seed=9), outputs / "sim-twin-dataset")
    write_json(outputs / "sim-grade" / "results.json", sim_results())
    shutil.copy(PROJECT / "solution" / "reflections.md", folder / "reflections.md")
    return folder
