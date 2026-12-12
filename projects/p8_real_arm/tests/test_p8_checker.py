# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P8's checker measures every check from the hand-in's files and refuses what does not count (ADR-065).

The hand-ins are synthetic (`tests/plugins/p8_hand_ins.py`): files in the formats Benchtop's tools write,
with made-up readings, since no SO-101 is available (D5). Each check is tested from both sides.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import p8_hand_ins as p8
import pytest

from benchtop_lab.checkers import checker_for
from benchtop_lab.checkers.p8_real_arm import (
    CALIB_REPORT,
    CHECKS,
    DOCTOR_REPORT,
    EVAL_LOG,
    NOMINAL_EPISODES,
    REAL_DATASET,
    SIM_GRADE,
    measure,
)

if TYPE_CHECKING:
    from benchtop_lab.checkers import Measurement

PROJECT: Final = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def complete(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A complete hand-in (copy it before changing anything)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        return p8.build(tmp_path_factory.mktemp("p8") / "complete")


@pytest.fixture
def hand_in(complete: Path, tmp_path: Path) -> Path:
    """A complete hand-in of one's own to change."""
    return Path(shutil.copytree(complete, tmp_path / "hand-in"))


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _values(hand_in: Path) -> Measurement:
    return measure(PROJECT, hand_in)


def _value(hand_in: Path, check: str) -> float | None:
    return _values(hand_in).values.get(check)


def _note(hand_in: Path, check: str) -> str:
    return _values(hand_in).notes[check]


def test_the_checker_is_registered_and_measures_a_complete_hand_in(hand_in: Path) -> None:
    measured = checker_for("p8_real_arm")
    assert measured is not None
    result = measured(PROJECT, hand_in)
    assert tuple(item.check for item in result.checks) == CHECKS
    assert result.values == {
        "calib_passed": 1.0,
        "calib_max_offset_deg": 2.4,
        "calib_matches_eval": 1.0,
        "dataset_episodes": 54.0,
        "doctor_errors": 0.0,
        "real_trials": 20.0,
        "real_complete": 1.0,
        "real_successes": 14.0,
        "real_success_rate": 0.7,
        "real_success_lb95": pytest.approx(0.4810, abs=1e-4),
        "real_zones_tested": 9.0,
        "real_zones_succeeded": 7.0,
        "real_videos": 20.0,
        "unfilmed_trials": 0.0,
        "sim_grade_nominal": 1.0,
    }
    assert "71 of 100" in result.notes["sim_grade_nominal"]
    assert "elbow_flex" in result.notes["calib_max_offset_deg"]


def test_an_empty_hand_in_measures_nothing_and_says_how_to_make_each_file(tmp_path: Path) -> None:
    result = _values(tmp_path)
    assert result.values == {}
    notes = result.notes
    assert "benchtop real calib-check" in notes["calib_passed"]
    assert "lerobot-record" in notes["dataset_episodes"]
    assert "benchtop real eval" in notes["real_trials"]
    assert "benchtop grade ../p4_seeing_is_believing" in notes["sim_grade_nominal"]
    assert "needs both reports" in notes["calib_matches_eval"]


def test_checks_json_is_never_read(hand_in: Path) -> None:
    (hand_in / "checks.json").write_text(json.dumps({"real_success_lb95": 0.99}), encoding="utf-8")
    assert _value(hand_in, "real_success_lb95") == pytest.approx(0.4810, abs=1e-4)


# --- calibration ------


def test_an_offset_at_the_bar_fails_the_calibration(hand_in: Path) -> None:
    p8.write_json(hand_in / CALIB_REPORT, p8.calib_report(worst=3.0, degrees=4.0))
    assert _value(hand_in, "calib_passed") == 0.0, "looser thresholds are refused"
    p8.write_json(hand_in / CALIB_REPORT, p8.calib_report(worst=3.0))
    assert _value(hand_in, "calib_passed") == 0.0
    assert _value(hand_in, "calib_max_offset_deg") == 3.0
    assert "elbow_flex 3.00" in _note(hand_in, "calib_passed")


def test_looser_thresholds_are_refused_even_when_the_offsets_would_pass(hand_in: Path) -> None:
    p8.write_json(hand_in / CALIB_REPORT, p8.calib_report(worst=1.0, degrees=10.0))
    assert _value(hand_in, "calib_passed") == 0.0
    assert "--threshold" in _note(hand_in, "calib_passed")


def test_stricter_thresholds_are_judged_at_the_defaults(hand_in: Path) -> None:
    report = p8.calib_report(worst=2.4, degrees=1.0)
    assert report["verdict"] == "fail"
    p8.write_json(hand_in / CALIB_REPORT, report)
    assert _value(hand_in, "calib_passed") == 1.0


def test_a_rehearsal_is_not_a_check_of_real_arms(hand_in: Path) -> None:
    p8.write_json(hand_in / CALIB_REPORT, p8.calib_report(rehearsal=True))
    assert _value(hand_in, "calib_passed") == 0.0
    assert _value(hand_in, "calib_max_offset_deg") is None
    assert "rehearsal" in _note(hand_in, "calib_passed")


def test_an_edited_calibration_report_is_refused(hand_in: Path) -> None:
    report = p8.calib_report(worst=4.0)
    report["joints"][2] |= {"max_abs_offset": 1.0, "status": "pass"}
    report["verdict"] = "pass"
    p8.write_json(hand_in / CALIB_REPORT, report)
    assert _value(hand_in, "calib_passed") is None
    assert "not a usable calibration check report" in _note(hand_in, "calib_passed")
    (hand_in / CALIB_REPORT).write_text("not json", encoding="utf-8")
    assert _value(hand_in, "calib_max_offset_deg") is None


def test_the_evaluated_follower_must_be_the_checked_one(hand_in: Path) -> None:
    p8.write_json(hand_in / CALIB_REPORT, p8.calib_report(follower="another_arm"))
    assert _value(hand_in, "calib_matches_eval") == 0.0
    assert "another_arm" in _note(hand_in, "calib_matches_eval")


def test_a_recalibration_between_check_and_evaluation_is_caught(hand_in: Path) -> None:
    p8.write_log(hand_in, p8.eval_log(sha="ab" * 32))
    assert _value(hand_in, "calib_matches_eval") == 0.0
    assert "recalibrated" in _note(hand_in, "calib_matches_eval")


def test_an_evaluation_without_the_calibration_hash_does_not_match(hand_in: Path) -> None:
    p8.write_log(hand_in, p8.eval_log(sha=None))
    assert _value(hand_in, "calib_matches_eval") == 0.0
    assert "--calib-check" in _note(hand_in, "calib_matches_eval")


# --- the real dataset ------


def test_a_dataset_recorded_in_the_simulator_is_not_real(hand_in: Path) -> None:
    log = hand_in / REAL_DATASET / "meta" / "benchtop" / "recording.json"
    data = json.loads(log.read_text(encoding="utf-8"))
    data["config"]["kind"] = "benchtop-teleop"
    log.write_text(json.dumps(data), encoding="utf-8")
    assert _value(hand_in, "dataset_episodes") is None
    assert "recorded in the simulator" in _note(hand_in, "dataset_episodes")
    assert _note(hand_in, "doctor_errors") == "see `dataset_episodes`"
    log.write_text("not json", encoding="utf-8")
    assert _value(hand_in, "dataset_episodes") == 54.0, "an unreadable log names no recorder"


def test_errors_in_the_handed_in_report_count(hand_in: Path) -> None:
    """The video checks run only with --video, so the handed-in report's errors count too."""
    path = hand_in / DOCTOR_REPORT
    path.write_text(_with_an_error(path.read_text(encoding="utf-8")), encoding="utf-8")
    assert _value(hand_in, "doctor_errors") == 1.0
    assert "1 in `outputs/real-dataset-doctor/doctor-report.json`" in _note(hand_in, "doctor_errors")


def _with_an_error(text: str) -> str:
    """A doctor report with one more error finding, every number recomputed so that it still validates."""
    from benchtop_data import DoctorReport, Finding, Severity
    from benchtop_data.models import check_number
    from benchtop_data.scoring import CheckStatus, check_penalty, overall_score, status_for

    report = DoctorReport.model_validate_json(text)
    target = next(check for check in report.checks if check.status is not CheckStatus.SKIPPED)
    finding = Finding(
        check_id=target.check_id,
        severity=Severity.ERROR,
        title="A planted error",
        detail="Planted by the test.",
        episodes=(3,),
        fix="Nothing.",
        docs_url="https://example.org",
    )
    findings = sorted([*report.findings, finding], key=lambda f: (check_number(f.check_id), f.severity.rank))
    own = [f for f in findings if f.check_id == target.check_id]
    checks = [
        check.model_copy(
            update={
                "status": status_for(f.severity for f in own),
                "penalty": check_penalty(((f.severity, f.episodes) for f in own), report.dataset.n_episodes),
            }
        )
        if check is target
        else check
        for check in report.checks
    ]
    score = overall_score(
        ((c.weight, c.penalty) for c in checks if c.status is not CheckStatus.SKIPPED), has_error=True
    )
    edited = report.model_copy(update={"findings": tuple(findings), "checks": tuple(checks), "score": score})
    return DoctorReport.model_validate_json(edited.model_dump_json()).model_dump_json()


def test_a_report_of_another_dataset_does_not_count(hand_in: Path, tmp_path: Path) -> None:
    p8.write_real_dataset(tmp_path / "other", episodes=50)
    shutil.copy(tmp_path / "other" / DOCTOR_REPORT, hand_in / DOCTOR_REPORT)
    assert _value(hand_in, "dataset_episodes") == 54.0
    assert _value(hand_in, "doctor_errors") is None
    assert "dataset changed" in _note(hand_in, "doctor_errors")


def test_a_report_with_other_thresholds_does_not_count(hand_in: Path) -> None:
    path = hand_in / DOCTOR_REPORT
    report = json.loads(path.read_text(encoding="utf-8"))
    report["config"]["joints"]["margin_deg"] *= 10
    path.write_text(json.dumps(report), encoding="utf-8")
    assert _value(hand_in, "doctor_errors") is None
    assert "--config" in _note(hand_in, "doctor_errors")


def test_a_report_without_the_camera_checks_does_not_count_for_a_dataset_with_cameras(hand_in: Path) -> None:
    from types import SimpleNamespace

    from benchtop_data.dataset import load_dataset
    from benchtop_lab.checkers.p8_dataset import _handed_report

    dataset = load_dataset(hand_in / REAL_DATASET)
    camera = SimpleNamespace(is_camera=True)
    features = {**dataset.features, "observation.images.front": camera}
    filmed = SimpleNamespace(episodes=dataset.episodes, features=features)
    errors, why = _handed_report(hand_in, filmed)  # type: ignore[arg-type]
    assert errors is None
    assert "--video" in why
    assert _handed_report(hand_in, dataset) == (0, ""), "a dataset without cameras has nothing to film"


def test_a_missing_or_broken_doctor_report_does_not_count(hand_in: Path) -> None:
    (hand_in / DOCTOR_REPORT).write_text("{}", encoding="utf-8")
    assert _value(hand_in, "doctor_errors") is None
    (hand_in / DOCTOR_REPORT).unlink()
    assert "--video --out" in _note(hand_in, "doctor_errors")


def test_an_unreadable_dataset_is_reported(hand_in: Path) -> None:
    shutil.rmtree(hand_in / REAL_DATASET / "data")
    assert _value(hand_in, "dataset_episodes") is None
    note = _note(hand_in, "dataset_episodes")
    assert "cannot be read as a LeRobot dataset" in note
    assert "lerobot-record" in note
    assert str(hand_in) not in note, "no absolute path in a report"
    assert str(hand_in.resolve()) not in note


# --- the evaluation ------


def test_an_unfinished_evaluation_is_measured_as_it_is(hand_in: Path) -> None:
    p8.write_log(hand_in, p8.eval_log(trials=12))
    values = _values(hand_in).values
    assert (values["real_trials"], values["real_complete"]) == (12.0, 0.0)
    assert "--resume" in _note(hand_in, "real_complete")


def test_an_edited_log_is_refused(hand_in: Path) -> None:
    path = hand_in / EVAL_LOG
    data = json.loads(path.read_text(encoding="utf-8"))
    data["summary"]["successes"] = 20
    path.write_text(json.dumps(data), encoding="utf-8")
    values = _values(hand_in).values
    assert not any(key.startswith("real_") for key in values)
    assert "not a valid real evaluation log" in _note(hand_in, "real_trials")


def test_missing_and_empty_videos_are_unfilmed(hand_in: Path) -> None:
    videos = hand_in / "outputs" / "real-eval" / "videos"
    (videos / "trial-03.mp4").unlink()
    (videos / "trial-07.mp4").write_bytes(b"")
    assert _value(hand_in, "real_videos") == 18.0
    assert _value(hand_in, "unfilmed_trials") == 2.0
    assert "3, 7" in _note(hand_in, "unfilmed_trials")


def test_one_video_named_for_every_trial_counts_once(hand_in: Path) -> None:
    log = p8.eval_log()
    same = log.model_copy(
        update={"trials": [trial.model_copy(update={"video": "videos/trial-01.mp4"}) for trial in log.trials]}
    )
    p8.write_log(hand_in, same)
    assert _value(hand_in, "real_videos") == 1.0
    assert _value(hand_in, "unfilmed_trials") == 19.0


def test_videos_outside_the_hand_in_do_not_count(hand_in: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere.mp4"
    outside.write_bytes(p8.video_bytes(1))
    log = p8.eval_log()
    trials = [
        trial.model_copy(update={"video": str(outside) if trial.index == 1 else "../../../elsewhere.mp4"})
        if trial.index <= 2
        else trial
        for trial in log.trials
    ]
    p8.write_log(hand_in, log.model_copy(update={"trials": trials}))
    assert _value(hand_in, "unfilmed_trials") == 2.0


def test_a_file_that_is_not_a_video_does_not_count(hand_in: Path) -> None:
    videos = hand_in / "outputs" / "real-eval" / "videos"
    (videos / "trial-02.mp4").write_text("x\n" * 1000, encoding="utf-8")
    (videos / "trial-04.mp4").write_bytes(p8.video_bytes(4, size=200))
    assert _value(hand_in, "unfilmed_trials") == 2.0
    assert "2, 4" in _note(hand_in, "unfilmed_trials")


@pytest.mark.parametrize("video", ["videos/loop.mp4", "videos/trial\x00.mp4"])
def test_a_video_path_that_cannot_be_resolved_is_unfilmed(hand_in: Path, video: str) -> None:
    """Regression: a symlink loop or a NUL character crashed `benchtop grade` (S62 review)."""
    videos = hand_in / "outputs" / "real-eval" / "videos"
    (videos / "loop.mp4").symlink_to("loop.mp4")
    log = p8.eval_log()
    trials = [t.model_copy(update={"video": video}) if t.index == 1 else t for t in log.trials]
    p8.write_log(hand_in, log.model_copy(update={"trials": trials}), videos=False)
    assert _value(hand_in, "unfilmed_trials") == 1.0
    assert _value(hand_in, "real_videos") == 19.0


def test_a_trial_logged_without_a_video_is_unfilmed(hand_in: Path) -> None:
    log = p8.eval_log()
    trials = [t.model_copy(update={"video": None}) if t.index == 9 else t for t in log.trials]
    p8.write_log(hand_in, log.model_copy(update={"trials": trials}), videos=False)
    assert _value(hand_in, "unfilmed_trials") == 1.0
    assert "9 (" in _note(hand_in, "unfilmed_trials")


def test_is_video_knows_the_common_containers() -> None:
    from benchtop_lab.checkers.p8_real_arm import is_video

    assert is_video(b"\x00\x00\x00\x20ftypqt  ")
    assert is_video(b"\x1aE\xdf\xa3" + bytes(8))
    assert is_video(b"RIFF\x00\x00\x00\x00AVI ")
    assert not is_video(b"x\nx\nx\nx\nx\nx\n")
    assert not is_video(b"")


def test_a_symlink_out_of_the_hand_in_does_not_count(hand_in: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere.mp4"
    outside.write_bytes(p8.video_bytes(5))
    video = hand_in / "outputs" / "real-eval" / "videos" / "trial-05.mp4"
    video.unlink()
    video.symlink_to(outside)
    assert _value(hand_in, "unfilmed_trials") == 1.0


# --- the sim grade ------


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"kind": "expert", "ref": "expert", "checkpoint_sha256": None}, "expert"),
        ({"episodes": 10, "successes": 7}, "--episodes"),
        ({"id": "act_front_only"}, "no policy `act_vision`"),
    ],
)
def test_only_the_twins_full_nominal_grade_counts(hand_in: Path, change: dict[str, Any], why: str) -> None:
    p8.write_json(hand_in / SIM_GRADE, p8.sim_results(**change))
    assert _value(hand_in, "sim_grade_nominal") == 0.0
    assert why in _note(hand_in, "sim_grade_nominal")


def test_a_grade_of_another_project_does_not_count(hand_in: Path) -> None:
    data = p8.sim_results() | {"project": "p3_first_policy"}
    p8.write_json(hand_in / SIM_GRADE, data)
    assert _value(hand_in, "sim_grade_nominal") == 0.0
    assert "not P4" in _note(hand_in, "sim_grade_nominal")


def test_an_expert_relabelled_as_a_checkpoint_does_not_count(hand_in: Path) -> None:
    """Regression: grading `act_vision=expert` and editing only `kind` passed (S62 review)."""
    p8.write_json(hand_in / SIM_GRADE, p8.sim_results(ref="expert", checkpoint_sha256=None))
    assert _value(hand_in, "sim_grade_nominal") == 0.0
    p8.write_json(hand_in / SIM_GRADE, p8.sim_results(ref="expert"))
    assert _value(hand_in, "sim_grade_nominal") == 0.0


def test_made_up_episodes_on_other_seeds_do_not_count(hand_in: Path) -> None:
    data = p8.sim_results()
    for k, episode in enumerate(data["policies"][0]["suites"][0]["episodes"]):
        episode["seed"] = k
    p8.write_json(hand_in / SIM_GRADE, data)
    assert _value(hand_in, "sim_grade_nominal") == 0.0
    assert "did not run the exam seeds" in _note(hand_in, "sim_grade_nominal")


def test_a_validation_split_does_not_count(hand_in: Path) -> None:
    data = p8.sim_results()
    data["policies"][0]["suites"][0]["split"] = "val"
    p8.write_json(hand_in / SIM_GRADE, data)
    assert _value(hand_in, "sim_grade_nominal") == 0.0
    assert "unperturbed exam suite" in _note(hand_in, "sim_grade_nominal")


def test_without_p4s_rubric_the_sim_grade_is_unmeasured(hand_in: Path, tmp_path: Path) -> None:
    lonely = tmp_path / "projects" / "p8_real_arm"
    lonely.mkdir(parents=True)
    result = measure(lonely, hand_in)
    assert result.values.get("sim_grade_nominal") is None
    assert "P4's rubric cannot be read" in result.notes["sim_grade_nominal"]


def test_a_perturbed_or_missing_suite_does_not_count(hand_in: Path) -> None:
    data = p8.sim_results()
    data["policies"][0]["suites"][0]["suite_id"] = "lighting"
    p8.write_json(hand_in / SIM_GRADE, data)
    assert _value(hand_in, "sim_grade_nominal") == 0.0
    assert "no `nominal` suite" in _note(hand_in, "sim_grade_nominal")
    data["policies"][0]["suites"][0] |= {
        "suite_id": "nominal",
        "perturbation": {"family": "lighting", "severity": 2},
    }
    p8.write_json(hand_in / SIM_GRADE, data)
    assert _value(hand_in, "sim_grade_nominal") == 0.0


def test_a_broken_sim_grade_is_refused(hand_in: Path) -> None:
    (hand_in / SIM_GRADE).write_text('{"project": "p4_seeing_is_believing"}', encoding="utf-8")
    assert _value(hand_in, "sim_grade_nominal") is None
    assert "not a usable `benchtop grade` result" in _note(hand_in, "sim_grade_nominal")


def test_the_nominal_episode_count_is_p4s() -> None:
    from benchtop_grade.documents import load_rubric

    p4 = load_rubric(PROJECT.parent / "p4_seeing_is_believing" / "rubric.yaml")
    assert p4.suite("nominal").episodes == NOMINAL_EPISODES


def test_an_oversized_file_is_refused(hand_in: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import benchtop_lab.checkers._p8_files as files

    monkeypatch.setattr(files, "MAX_JSON_BYTES", 10)
    values = _values(hand_in)
    assert {key: values.values.get(key) for key in ("calib_passed", "real_trials", "sim_grade_nominal")} == {
        "calib_passed": None,
        "real_trials": None,
        "sim_grade_nominal": None,
    }
    assert "bytes" in values.notes["calib_passed"]
    assert "bytes" in values.notes["real_trials"]


def test_reports_symlinked_out_of_the_hand_in_are_refused(hand_in: Path, tmp_path: Path) -> None:
    """In a --batch, one submission must not be able to point at another's files."""
    for relative in (CALIB_REPORT, EVAL_LOG, SIM_GRADE):
        outside = tmp_path / Path(relative).name
        shutil.move(hand_in / relative, outside)
        (hand_in / relative).symlink_to(outside)
    values = _values(hand_in)
    assert values.values.get("calib_passed") is None
    assert values.values.get("real_trials") is None
    assert values.values.get("sim_grade_nominal") is None
    assert "outside your hand-in" in values.notes["calib_passed"]
    dataset = hand_in / REAL_DATASET
    shutil.move(dataset, tmp_path / "dataset")
    dataset.symlink_to(tmp_path / "dataset")
    assert "outside your hand-in" in _note(hand_in, "dataset_episodes")


def test_a_missing_hand_in_names_each_file_once(tmp_path: Path) -> None:
    notes = _values(tmp_path).notes
    assert notes["calib_max_offset_deg"] == "see `calib_passed`"
    assert notes["real_videos"] == "see `real_trials`"
    assert notes["calib_matches_eval"] == "needs both reports; see `calib_passed`"
