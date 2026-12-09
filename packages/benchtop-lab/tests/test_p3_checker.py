# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's checker (benchtop_lab.checkers.p3_first_policy): the scaling checks are measured from the files the
experiment left, and a record that its files do not bear out counts for nothing."""

from __future__ import annotations

import json
import shutil
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from benchtop_grade.documents import load_results
from benchtop_lab.checkers import Measurement, checker_for
from benchtop_lab.checkers.p3_first_policy import RERUN, measure
from benchtop_lab.scaling import RECORD, read_record, run_experiment, write_record

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import Chapter7


@pytest.fixture
def hand_in(p3_project: Path, chapter7: Chapter7) -> Path:
    """A finished scaling experiment: 25, 50 and 100 demonstrations, each predicted before its grade."""
    run_experiment(p3_project, runner=chapter7, say=lambda _: None, baseline=None)
    return p3_project


def checks(project: Path) -> tuple[dict[str, float], dict[str, str]]:
    measured = measure(project, project)
    return measured.values, measured.notes


def edit_run(project: Path, demonstrations: int, **update: Any) -> None:
    record = read_record(project / RECORD)
    assert record is not None
    runs = [
        run.model_copy(update=update) if run.demonstrations == demonstrations else run for run in record.runs
    ]
    write_record(record.model_copy(update={"runs": runs}), project / RECORD)


CHECKPOINT_25 = "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model"


def retrain(project: Path, **update: Any) -> None:
    """Rewrite the 25-demonstration checkpoint's train_config.json with other settings."""
    path = project / CHECKPOINT_25 / "train_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**config, **update}), encoding="utf-8")


def escape(project: Path, relative: str) -> None:
    """Move a file out of the hand-in and leave a symbolic link to it: the same bytes, outside the folder."""
    path = project / relative
    outside = project.parent / f"outside-{path.name}"
    shutil.move(path, outside)
    path.symlink_to(outside)


def edit_grade(project: Path, *, seeds: bool = False, **suite_update: Any) -> None:
    """Edit the 25-demonstration practice grade's suite (or shift its seeds) as another run would have it."""
    path = project / "outputs/scaling/grade-25/results.json"
    results = load_results(path)
    policy = results.policies[0]
    suite = policy.suites[0]
    if seeds:
        episodes = [e.model_copy(update={"seed": e.seed + 1}) for e in suite.episodes]
        suite_update["episodes"] = episodes
    suite = suite.model_copy(update=suite_update)
    policy = policy.model_copy(update={"suites": [suite]})
    path.write_text(results.model_copy(update={"policies": [policy]}).model_dump_json(), encoding="utf-8")


def test_a_finished_experiment_has_three_sizes_all_predicted(hand_in: Path) -> None:
    values, notes = checks(hand_in)
    assert values == {"scaling_sizes": 3.0, "scaling_predicted": 3.0}
    assert notes["scaling_sizes"].endswith("the files it names: 25, 50, 100.")
    assert notes["scaling_predicted"].endswith("before their grade: 25, 50, 100.")


def test_the_grader_finds_the_checker(hand_in: Path) -> None:
    checker = checker_for("p3_first_policy")
    assert checker is not None
    measured = checker(hand_in, hand_in)
    assert isinstance(measured, Measurement)
    assert [item.check for item in measured.checks] == ["scaling_sizes", "scaling_predicted"]


def test_no_record_measures_nothing_and_says_how_to_make_one(p3_project: Path) -> None:
    values, notes = checks(p3_project)
    assert values == {}
    assert notes["scaling_sizes"] == f"{RECORD} does not exist. {RERUN}"
    assert "starter/scaling.py" in RERUN


def test_a_damaged_record_measures_nothing(p3_project: Path) -> None:
    (p3_project / "outputs").mkdir()
    (p3_project / RECORD).write_text("{}", encoding="utf-8")
    (p3_project / RECORD).write_text('{"runs": [{"demonstrations": 0}]}', encoding="utf-8")
    values, notes = checks(p3_project)
    assert values == {}
    assert "is not a scaling record" in notes["scaling_predicted"]
    assert "Next: Delete" in notes["scaling_predicted"]


def test_successes_typed_into_the_record_do_not_count(hand_in: Path) -> None:
    edit_run(hand_in, 50, successes=4, rate=4 / 30)
    values, notes = checks(hand_in)
    assert values == {"scaling_sizes": 2.0, "scaling_predicted": 2.0}
    assert "50 not counted: the record says 4 successes but its grade has 3" in notes["scaling_sizes"]


@pytest.mark.parametrize(
    ("tamper", "reason"),
    [
        (
            lambda p: (p / "outputs/scaling/grade-25/results.json").unlink(),
            "its grade outputs/scaling/grade-25/",
        ),
        (
            lambda p: (p / "outputs/scaling/grade-25/results.json").write_text("{}"),
            "is not a valid results.json",
        ),
        (
            lambda p: (
                p / "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model/model.safetensors"
            ).write_bytes(b"retrained"),
            "are not the ones its grade graded",
        ),
        (
            lambda p: shutil.rmtree(p / "outputs/scaling/demos-25"),
            "its training dataset outputs/scaling/demos-25 is",
        ),
        (
            lambda p: (p / "outputs/scaling/demos-25/meta/info.json").write_text(
                json.dumps({"total_episodes": 400, "total_frames": 1})
            ),
            "its checkpoint was trained on 400 demonstrations",
        ),
        (
            lambda p: (
                p / "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model/train_config.json"
            ).write_text(
                json.dumps(
                    {
                        "policy": {"type": "benchtop_mlp"},
                        "dataset": {"root": "../../elsewhere"},
                        "steps": 20_000,
                        "batch_size": 256,
                    }
                )
            ),
            "is outside the hand-in folder",
        ),
        (
            lambda p: retrain(p, steps=20, batch_size=8),
            "trained for 20 steps of 8, not chapter 2's benchtop_mlp recipe (20,000 steps of 256)",
        ),
        (
            lambda p: retrain(p, policy={"type": "act"}),
            "its checkpoint's policy type is `act`, trained for 20,000 steps of 256, not chapter 2's",
        ),
        (lambda p: escape(p, "outputs/scaling/demos-25/meta/info.json"), "is outside the hand-in folder"),
        (
            lambda p: escape(
                p, "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model/model.safetensors"
            ),
            "are not the ones its grade graded",
        ),
        (lambda p: edit_grade(p, split="train"), "did not run the rubric's practice suite"),
        (lambda p: edit_grade(p, region="extrapolation"), "did not run the rubric's practice suite"),
        (lambda p: edit_grade(p, seeds=True), "did not run the rubric's practice seeds"),
        (
            lambda p: (
                p / "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model/train_config.json"
            ).write_text("{}"),
            "has no readable train_config.json",
        ),
    ],
)
def test_a_size_whose_files_do_not_bear_it_out_is_not_counted(
    hand_in: Path, tamper: Any, reason: str
) -> None:
    tamper(hand_in)
    values, notes = checks(hand_in)
    assert values["scaling_sizes"] == 2.0
    rejected = notes["scaling_sizes"].partition("25 not counted: ")[2]
    assert reason in rejected


def test_paths_outside_the_hand_in_are_not_followed(hand_in: Path) -> None:
    edit_run(hand_in, 100, results="../../etc/results.json")
    values, notes = checks(hand_in)
    assert values["scaling_sizes"] == 2.0
    assert "100 not counted: its files point outside the hand-in folder" in notes["scaling_sizes"]


def test_a_grade_of_another_project_is_not_counted(hand_in: Path) -> None:
    path = hand_in / "outputs/scaling/grade-50/results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(data | {"project": "p4_seeing_is_believing"}), encoding="utf-8")
    _, notes = checks(hand_in)
    assert (
        "50 not counted: its grade outputs/scaling/grade-50/results.json is of project p4"
        in notes["scaling_sizes"]
    )


def test_a_grade_of_another_checkpoint_is_not_counted(hand_in: Path) -> None:
    edit_run(hand_in, 50, checkpoint="outputs/scaling/mlp-100/checkpoints/last/pretrained_model")
    _, notes = checks(hand_in)
    assert (
        "50 not counted: outputs/scaling/grade-50/results.json has no practice grade of"
        in notes["scaling_sizes"]
    )


def test_a_grade_of_another_length_is_not_counted(hand_in: Path) -> None:
    rubric = yaml.safe_load((hand_in / "rubric.yaml").read_text(encoding="utf-8"))
    rubric["suites"][1]["episodes"] = 20
    (hand_in / "rubric.yaml").write_text(yaml.safe_dump(rubric), encoding="utf-8")
    values, notes = checks(hand_in)
    assert values["scaling_sizes"] == 0.0
    assert "its practice grade ran 30 episodes, not the rubric's 20" in notes["scaling_sizes"]


def test_a_grade_larger_than_the_cap_is_not_read(hand_in: Path) -> None:
    from benchtop_lab.scaling.evidence import MAX_JSON_BYTES

    with (hand_in / "outputs/scaling/grade-50/results.json").open("a", encoding="utf-8") as results:
        results.write(" " * MAX_JSON_BYTES)  # still valid JSON, but batch grading reads untrusted hand-ins
    values, notes = checks(hand_in)
    assert values["scaling_sizes"] == 2.0
    assert (
        "50 not counted: its grade outputs/scaling/grade-50/results.json is larger than 16,777,216 bytes"
        in (notes["scaling_sizes"])
    )


def test_a_prediction_edited_after_the_run_is_not_counted(hand_in: Path) -> None:
    reflections = hand_in / "reflections.md"
    text = reflections.read_text(encoding="utf-8")
    reflections.write_text(text.replace("- 50 demonstrations: 6 of 30", "- 50 demonstrations: 3 of 30"))
    values, notes = checks(hand_in)
    assert values == {"scaling_sizes": 3.0, "scaling_predicted": 2.0}
    assert (
        "50: the prediction read before the grade was 6, reflections.md now says 3"
        in notes["scaling_predicted"]
    )


def test_a_prediction_deleted_after_the_run_is_not_counted(hand_in: Path) -> None:
    reflections = hand_in / "reflections.md"
    reflections.write_text(
        reflections.read_text(encoding="utf-8").replace("- 25 demonstrations: 3 of 30", "")
    )
    _, notes = checks(hand_in)
    assert (
        "25: the prediction read before the grade was 3, reflections.md now says no prediction"
        in notes["scaling_predicted"]
    )


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "reflections.md does not exist."),
        (
            "## scaling_prediction\n- 25 demonstrations: 3 of 100\n",
            "reflections.md cannot be read: The prediction `- 25 demonstrations: 3 of 100` is out of 100"
            " episodes; the practice suite has 30. Write it as `- 25 demonstrations: <successes> of 30` in"
            " reflections.md;",
        ),
        (
            "## scaling_prediction\n- 25 demonstrations: 3 of 30\n- 25 demonstrations: 4 of 30\n",
            "reflections.md cannot be read: reflections.md predicts two different numbers for 25"
            " demonstrations.",
        ),
        (b"\xff\xfe", "reflections.md cannot be read as UTF-8 text"),
        ("x" * (1024 * 1024 + 1), "reflections.md is larger than 1,048,576 bytes"),
    ],
    ids=["missing", "out-of-another-count", "two-numbers", "not-utf8", "too-large"],
)
def test_unreadable_reflections_count_no_prediction_and_say_why(
    hand_in: Path, content: str | bytes | None, reason: str
) -> None:
    reflections = hand_in / "reflections.md"
    if content is None:
        reflections.unlink()
    elif isinstance(content, bytes):
        reflections.write_bytes(content)
    else:
        reflections.write_text(content, encoding="utf-8")
    values, notes = checks(hand_in)
    assert values == {"scaling_sizes": 3.0, "scaling_predicted": 0.0}
    assert reason in notes["scaling_predicted"]


def test_a_prediction_read_after_the_grade_is_not_counted(hand_in: Path) -> None:
    record = read_record(hand_in / RECORD)
    assert record is not None
    late = record.runs[2].graded_at_utc + timedelta(seconds=1)
    edit_run(hand_in, 100, predicted_at_utc=late)
    values, notes = checks(hand_in)
    assert values["scaling_predicted"] == 2.0
    assert "100: its prediction was read after its grade finished" in notes["scaling_predicted"]


def test_an_unpredicted_point_counts_as_a_size_only(hand_in: Path) -> None:
    edit_run(hand_in, 25, prediction=None, predicted_at_utc=None)
    values, notes = checks(hand_in)
    assert values == {"scaling_sizes": 3.0, "scaling_predicted": 2.0}
    assert "25: no prediction was read before its grade" in notes["scaling_predicted"]
