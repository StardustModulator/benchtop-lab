# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0's checker (benchtop_lab.checkers.p0_setup): each check measured from a hand-in, and what it says when
a file is missing or wrong."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from benchtop_data.broken import broken_dataset
from benchtop_data.writer import write_dataset
from benchtop_lab.checkers import Measurement, checker_for
from benchtop_lab.checkers.p0_setup import (
    DATASET,
    DOCTOR,
    QUIZ_ANSWERS,
    REPLAY_LOG,
    doctor_failures,
    measure,
    measure_dataset,
    quiz_score,
    replay_steps,
)
from benchtop_lab.data.workspace import RECORDING_LOG

if TYPE_CHECKING:
    from collections.abc import Iterator

    from benchtop_data import DoctorReport

PROJECT = Path(__file__).resolve().parents[3] / "projects" / "p0_setup"
EPISODES = 10
CADENCE = (
    "INFO 2026-12-05 07:13:54 le_timer.py:617 Cadence summary — whole run · target 30 Hz (33.3 ms budget "
    "per tick): {ticks} ticks, 91 judged\n  effective cadence: 3.58 Hz over 25.4 s measured\n"
)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("p0") / "reach-teleop"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield write_dataset(broken_dataset(n_episodes=EPISODES).dataset, root).root


@pytest.fixture(scope="module")
def report(dataset: Path) -> DoctorReport:
    from benchtop_data import diagnose

    return diagnose(dataset)


@pytest.fixture
def cached(monkeypatch: pytest.MonkeyPatch, report: DoctorReport) -> None:
    """Reuse one dataset-doctor report: these tests are about the recording log, not the score."""
    from benchtop_lab.checkers import p0_setup

    monkeypatch.setattr(p0_setup, "_diagnose", lambda _: report)


def _hand_in(tmp_path: Path, dataset: Path, inputs: list[str] | None = None, task: str = "reach") -> Path:
    target = tmp_path / DATASET
    shutil.copytree(dataset, target)
    if inputs is not None:
        log = {
            "schema_version": 1,
            "config": {"kind": "benchtop-teleop", "task": task},
            "episodes": [{"seed": i, "input": kind} for i, kind in enumerate(inputs)],
        }
        (target / RECORDING_LOG).parent.mkdir(parents=True, exist_ok=True)
        (target / RECORDING_LOG).write_text(json.dumps(log))
    return tmp_path


def _doctor(results: list[dict[str, Any]]) -> str:
    return json.dumps({"schema_version": 1, "ok": True, "results": results, "fingerprint": {}})


def _check(check: str, status: str, *, required: bool = True) -> dict[str, Any]:
    return {"id": check, "title": check, "status": status, "required": required, "summary": "s"}


def test_p0_has_a_registered_checker_whose_ids_are_the_rubrics_checks() -> None:
    rubric = yaml.safe_load((PROJECT / "rubric.yaml").read_text())
    assert checker_for("p0_setup") is not None
    assert checker_for("p9_nothing") is None
    measured = measure(PROJECT, Path("/nonexistent-hand-in"))
    assert [item.check for item in measured.checks] == [check["id"] for check in rubric["checks"]]
    assert measured.values == {}  # nothing handed in, nothing measured
    assert all(item.detail for item in measured.checks)


def test_doctor_failures_counts_required_checks_that_failed(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    path = tmp_path / DOCTOR
    path.write_text(_doctor([_check("python", "pass"), _check("os", "fail", required=False)]))
    assert doctor_failures(tmp_path).value == 0.0
    path.write_text(_doctor([_check("python", "fail"), _check("mujoco-render", "fail"), _check("x", "warn")]))
    failed = doctor_failures(tmp_path)
    assert failed.value == 2.0
    assert failed.detail == "2 of 3 required checks failed in `outputs/doctor.json`: mujoco-render, python"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "no `outputs/doctor.json`"),
        ("{not json", "is not readable JSON"),
        ('{"results": "all fine"}', "is not the output of `benchtop doctor --json`"),
        ('{"results": [{"status": "pass"}]}', "is not the output of `benchtop doctor --json`"),
        ('[{"status": "fail", "required": true}]', "is not the output of `benchtop doctor --json`"),
        (json.dumps({"results": [_check("os", "fail", required=False)]}), "lists no required checks"),
    ],
    ids=["missing", "syntax", "string", "fields", "list", "no-required"],
)
def test_a_doctor_report_that_cannot_be_used_has_no_value(
    tmp_path: Path, text: str | None, message: str
) -> None:
    if text is not None:
        (tmp_path / "outputs").mkdir()
        (tmp_path / DOCTOR).write_text(text)
    measured = doctor_failures(tmp_path)
    assert measured.value is None
    assert message in measured.detail


def test_the_dataset_checks_match_benchtop_data_check(
    tmp_path: Path, dataset: Path, report: DoctorReport
) -> None:
    hand_in = _hand_in(tmp_path, dataset, ["keyboard"] * 9 + ["gamepad"])
    episodes, by_hand, errors, score = measure_dataset(hand_in)
    assert episodes.value == EPISODES
    assert by_hand.value == EPISODES
    assert by_hand.detail == "10 of 10 episodes by hand (1 gamepad, 9 keyboard)"
    assert errors.value == 0.0
    assert score.value == report.score


@pytest.mark.usefixtures("cached")
def test_scripted_episodes_are_not_counted_as_by_hand(tmp_path: Path, dataset: Path) -> None:
    hand_in = _hand_in(tmp_path, dataset, ["keyboard", "script"] * 5)
    by_hand = measure_dataset(hand_in)[1]
    assert by_hand.value == 5.0
    assert by_hand.detail == "5 of 10 episodes by hand (5 keyboard, 5 script)"


@pytest.mark.usefixtures("cached")
def test_episodes_with_keyboard_and_gamepad_both_open_are_by_hand(tmp_path: Path, dataset: Path) -> None:
    # Regression: `--input auto` with a gamepad logs `keyboard+gamepad`, which counted as not by hand.
    hand_in = _hand_in(tmp_path, dataset, ["keyboard+gamepad"] * 9 + ["keyboard+script"])
    by_hand = measure_dataset(hand_in)[1]
    assert by_hand.value == 9.0
    assert by_hand.detail == "9 of 10 episodes by hand (9 keyboard+gamepad, 1 keyboard+script)"


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (None, "no recording log"),
        (["keyboard"] * 11, "the recording log lists 11 episodes but the dataset holds 10"),
    ],
    ids=["no-log", "merged"],
)
@pytest.mark.usefixtures("cached")
def test_by_hand_is_zero_when_the_log_cannot_vouch_for_the_dataset(
    tmp_path: Path, dataset: Path, inputs: list[str] | None, message: str
) -> None:
    hand_in = _hand_in(tmp_path, dataset, inputs)
    if inputs is None:
        (hand_in / DATASET / RECORDING_LOG).unlink(missing_ok=True)
    by_hand = measure_dataset(hand_in)[1]
    assert by_hand.value == 0.0
    assert message in by_hand.detail


@pytest.mark.usefixtures("cached")
def test_a_dataset_of_another_task_does_not_count(tmp_path: Path, dataset: Path) -> None:
    hand_in = _hand_in(tmp_path, dataset, ["keyboard"] * EPISODES, task="push")
    episodes = measure_dataset(hand_in)[0]
    assert episodes.value == 0.0
    assert "says task `push`, and P0 asks for episodes of `reach`" in episodes.detail


@pytest.mark.usefixtures("cached")
def test_episodes_without_a_recording_log_naming_reach_do_not_count(tmp_path: Path, dataset: Path) -> None:
    """Regression (S42 review): deleting the log of another task's dataset must not pass the Pass check."""
    hand_in = _hand_in(tmp_path, dataset, ["keyboard"] * EPISODES)
    log = hand_in / DATASET / RECORDING_LOG
    data = json.loads(log.read_text())
    del data["config"]["task"]
    log.write_text(json.dumps(data))
    episodes = measure_dataset(hand_in)[0]
    assert (episodes.value, episodes.detail) == (
        0.0,
        "0 counted: its recording log names no task, and P0 asks for episodes of `reach`",
    )
    log.unlink()
    episodes = measure_dataset(hand_in)[0]
    assert episodes.value == 0.0
    assert "has no recording log" in episodes.detail
    assert "record it with `benchtop teleop`" in episodes.detail


@pytest.mark.usefixtures("cached")
def test_a_log_entry_without_an_input_is_labelled_unknown(tmp_path: Path, dataset: Path) -> None:
    """Regression (S42 review): the summary said "0 None" for entries with no `input`."""
    hand_in = _hand_in(tmp_path, dataset, ["keyboard"] * EPISODES)
    log = hand_in / DATASET / RECORDING_LOG
    data = json.loads(log.read_text())
    for entry in data["episodes"][:3]:
        del entry["input"]
    log.write_text(json.dumps(data))
    by_hand = measure_dataset(hand_in)[1]
    assert (by_hand.value, by_hand.detail) == (7.0, "7 of 10 episodes by hand (7 keyboard, 3 unknown)")


def test_a_folder_that_is_not_a_dataset_is_explained(tmp_path: Path) -> None:
    """Regression (S42 review): with a recording log but no readable dataset, nothing says "holds -1"."""
    (tmp_path / DATASET / RECORDING_LOG).parent.mkdir(parents=True)
    log = {"config": {"task": "reach"}, "episodes": [{"input": "keyboard"}] * 2}
    (tmp_path / DATASET / RECORDING_LOG).write_text(json.dumps(log))
    episodes, by_hand, errors, score = measure_dataset(tmp_path)
    assert episodes.value is None
    assert "could not read it" in episodes.detail
    assert (by_hand.value, by_hand.detail) == (None, episodes.detail)
    assert errors.value is None
    assert score.value is None
    assert " Next: " in episodes.detail  # the doctor's error and its next step, not run together
    missing = measure_dataset(tmp_path / "nothing")
    assert all(item.value is None and "benchtop teleop reach" in item.detail for item in missing)


def test_quiz_score_is_the_percent_right_with_what_was_wrong(tmp_path: Path) -> None:
    key = yaml.safe_load((PROJECT / "quiz-key.yaml").read_text())["answers"]
    answers = {qid: entry["answer"] for qid, entry in key.items()}
    (tmp_path / "outputs").mkdir()
    path = tmp_path / QUIZ_ANSWERS
    path.write_text(json.dumps(answers))
    assert quiz_score(PROJECT, tmp_path).value == 100.0
    wrong = next(letter for letter in "abcd" if letter != answers["q03"])
    path.write_text(json.dumps(answers | {"q03": wrong, "q05": "", "q99": "a"}))
    measured = quiz_score(PROJECT, tmp_path)
    assert measured.value == 80.0
    assert measured.detail == "8 of 10 right; wrong: q03; unanswered: q05; not a question: q99"


def test_quiz_score_has_no_value_without_answers_or_with_a_broken_file(tmp_path: Path) -> None:
    assert "answer the quiz in chapter 7" in quiz_score(PROJECT, tmp_path).detail
    (tmp_path / "outputs").mkdir()
    (tmp_path / QUIZ_ANSWERS).write_text("q01: b")
    measured = quiz_score(PROJECT, tmp_path)
    assert measured.value is None
    assert "is not a readable JSON file" in measured.detail
    assert quiz_score(tmp_path, tmp_path).value is None  # no quiz.yaml in that "project"


def test_replay_steps_reads_the_whole_run_cadence_summary(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    path = tmp_path / REPLAY_LOG
    window = CADENCE.format(ticks=30).replace("whole run", "last 30 ticks")
    path.write_text("INFO starting\n" + window + CADENCE.format(ticks=92) + window)
    measured = replay_steps(tmp_path)
    assert measured.value == 92.0
    assert measured.detail == "92 actions sent, from the cadence summary"
    path.write_text(window)
    assert replay_steps(tmp_path).value == 30.0  # an older LeRobot that only prints windows


def test_replay_steps_is_zero_for_an_unfinished_replay_and_none_without_a_log(tmp_path: Path) -> None:
    assert replay_steps(tmp_path).value is None
    (tmp_path / "outputs").mkdir()
    (tmp_path / REPLAY_LOG).write_text("INFO starting\nTraceback (most recent call last):\n")
    measured = replay_steps(tmp_path)
    assert measured.value == 0.0
    assert "the replay did not finish" in measured.detail


def test_a_huge_log_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchtop_lab.checkers import p0_setup

    monkeypatch.setattr(p0_setup, "MAX_LOG_BYTES", 10)
    (tmp_path / "outputs").mkdir()
    (tmp_path / REPLAY_LOG).write_text(CADENCE.format(ticks=5))
    measured = replay_steps(tmp_path)
    assert measured.value is None
    assert "more than the 10 bytes this checker reads" in measured.detail


def test_deeply_nested_json_is_explained_not_raised(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    (tmp_path / DOCTOR).write_text("[" * 100_000 + "]" * 100_000)
    measured = doctor_failures(tmp_path)
    assert measured.value is None
    assert "is not readable JSON" in measured.detail


def test_measurement_values_keep_only_measured_checks() -> None:
    from benchtop_lab.checkers import Measured

    measurement = Measurement((Measured("a", 1.0, "x"), Measured("b", None, "y")))
    assert measurement.values == {"a": 1.0}
    assert measurement.notes == {"a": "x", "b": "y"}
