# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's scaling experiment (`benchtop_lab.scaling.run_experiment`) with chapter 7's commands faked."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_results
from benchtop_lab.checkers.p3_first_policy import measure
from benchtop_lab.scaling import (
    BASELINE,
    PLOT,
    RECORD,
    Command,
    Recipe,
    ScalingRecord,
    checkpoint_facts,
    dataset_size,
    demo_command,
    grade_command,
    plan_for,
    read_record,
    run_experiment,
    train_command,
)
from benchtop_lab.scaling.commands import subprocess_runner
from benchtop_lab.scaling.evidence import inside, measured_run, same_checkpoint

if TYPE_CHECKING:
    from conftest import Chapter7

P3_PROJECT = Path(__file__).resolve().parents[3] / "projects" / "p3_first_policy"

WHEN = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
PER_SIZE = ["benchtop demo", "lerobot-train", "benchtop grade"]


def experiment(project: Path, runner: Chapter7, **options: Any) -> tuple[ScalingRecord, list[str]]:
    lines: list[str] = []
    record = run_experiment(project, runner=runner, say=lines.append, clock=lambda: WHEN, **options)
    return record, lines


def test_runs_each_size_in_order_and_writes_the_record_and_plot(p3_project: Path, chapter7: Chapter7) -> None:
    record, lines = experiment(p3_project, chapter7)
    assert chapter7.tools() == PER_SIZE * 3
    assert [run.demonstrations for run in record.runs] == [25, 50, 100]
    assert [run.prediction for run in record.runs] == [3, 6, 9]
    assert all(run.predicted_at_utc == WHEN for run in record.runs)
    first = record.runs[0]
    assert (first.successes, first.episodes) == (3, 30)
    assert first.frames == 25 * chapter7.FRAMES_PER_EPISODE
    assert (first.steps, first.batch_size) == (20_000, 256)
    assert first.dataset == "outputs/scaling/demos-25"
    assert first.checkpoint == "outputs/scaling/mlp-25/checkpoints/last/pretrained_model"
    assert first.graded_at_utc > WHEN
    assert read_record(p3_project / RECORD) == record
    assert (p3_project / PLOT).read_text(encoding="utf-8").startswith("<svg")
    assert "$ uv run benchtop demo pick_place --cameras none --episodes 25" in "\n".join(lines)
    assert "Prediction read from reflections.md: 3 of 30." in lines
    assert lines[-1] == f"\nWrote {RECORD} and {PLOT}."


def test_a_second_run_reuses_every_finished_size(p3_project: Path, chapter7: Chapter7) -> None:
    experiment(p3_project, chapter7)
    chapter7.calls.clear()
    record, lines = experiment(p3_project, chapter7)
    assert chapter7.calls == []
    assert len(record.runs) == 3
    assert lines.count("Already graded: 3 of 30 (kept, with its prediction).") == 3


def test_an_interrupted_size_resumes_from_its_finished_files(p3_project: Path, chapter7: Chapter7) -> None:
    chapter7.fail = "lerobot-train"
    with pytest.raises(BenchtopError, match="failed with exit status 2") as raised:
        experiment(p3_project, chapter7)
    assert "finished sizes are kept" in raised.value.fix
    assert chapter7.tools() == ["benchtop demo", "lerobot-train"]
    chapter7.fail = None
    chapter7.calls.clear()
    _, lines = experiment(p3_project, chapter7, sizes=[25])
    assert chapter7.tools() == ["lerobot-train", "benchtop grade"]
    assert "Reusing outputs/scaling/demos-25 (25 demonstrations)." in lines


def test_a_failed_grade_keeps_the_sizes_already_graded(p3_project: Path, chapter7: Chapter7) -> None:
    experiment(p3_project, chapter7, sizes=[25])
    chapter7.fail = "grade"
    with pytest.raises(BenchtopError, match="benchtop grade"):
        experiment(p3_project, chapter7)
    record = read_record(p3_project / RECORD)
    assert record is not None
    assert [run.demonstrations for run in record.runs] == [25]


def test_refuses_to_start_when_a_size_has_no_prediction(p3_project: Path, chapter7: Chapter7) -> None:
    with pytest.raises(BenchtopError, match="no prediction for 200 demonstrations") as raised:
        experiment(p3_project, chapter7, sizes=[25, 200])
    assert "- 200 demonstrations: <successes> of 30" in raised.value.fix
    assert chapter7.calls == []
    assert not (p3_project / RECORD).exists()


def test_the_starter_placeholders_are_not_predictions(p3_project: Path, chapter7: Chapter7) -> None:
    starter = (
        Path(__file__).resolve().parents[3] / "projects" / "p3_first_policy" / "starter" / "reflections.md"
    )
    shutil.copy(starter, p3_project / "reflections.md")
    with pytest.raises(BenchtopError, match="no prediction for 25 demonstrations"):
        experiment(p3_project, chapter7)
    assert chapter7.calls == []


def test_refuses_without_reflections(p3_project: Path, chapter7: Chapter7) -> None:
    (p3_project / "reflections.md").unlink()
    with pytest.raises(BenchtopError, match=r"no reflections\.md") as raised:
        experiment(p3_project, chapter7)
    assert "starter/reflections.md" in raised.value.fix


@pytest.mark.parametrize("sizes", [[], [0, 25]])
def test_refuses_sizes_that_are_not_positive(p3_project: Path, chapter7: Chapter7, sizes: list[int]) -> None:
    with pytest.raises(BenchtopError, match="not a list of positive numbers"):
        experiment(p3_project, chapter7, sizes=sizes)


def test_reads_the_prediction_again_just_before_each_grade(p3_project: Path, chapter7: Chapter7) -> None:
    reflections = p3_project / "reflections.md"

    def remove_the_prediction(command: Command) -> None:
        if Path(command.argv[0]).name == "lerobot-train":
            text = reflections.read_text(encoding="utf-8")
            reflections.write_text(text.replace("- 25 demonstrations: 3 of 30", ""), encoding="utf-8")

    chapter7.before = remove_the_prediction
    with pytest.raises(BenchtopError, match="no prediction for 25 demonstrations"):
        experiment(p3_project, chapter7)
    assert chapter7.tools() == ["benchtop demo", "lerobot-train"]


def test_refuses_a_dataset_folder_of_another_size(p3_project: Path, chapter7: Chapter7) -> None:
    chapter7.demo(p3_project, ("benchtop", "demo", "--episodes", "10", "--out", "outputs/scaling/demos-25"))
    with pytest.raises(BenchtopError, match="is not a dataset of 25 demonstrations") as raised:
        experiment(p3_project, chapter7)
    assert "rm -rf outputs/scaling/demos-25" in raised.value.fix
    assert chapter7.calls == []


def test_refuses_an_unfinished_training_folder(p3_project: Path, chapter7: Chapter7) -> None:
    (p3_project / "outputs/scaling/mlp-25/checkpoints").mkdir(parents=True)
    with pytest.raises(BenchtopError, match="holds no finished checkpoint") as raised:
        experiment(p3_project, chapter7)
    assert "rm -rf outputs/scaling/mlp-25" in raised.value.fix


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (
            {"steps": 20},
            "its checkpoint's policy type is `benchtop_mlp`, trained for 20 steps of 256, not chapter 2's",
        ),
        ({"dataset": {"root": "outputs/other-10"}}, "its checkpoint was trained on 10 demonstrations"),
    ],
    ids=["another-recipe", "another-dataset"],
)
def test_a_finished_checkpoint_trained_another_way_is_refused_before_its_grade(
    p3_project: Path, chapter7: Chapter7, edit: dict[str, Any], problem: str
) -> None:
    experiment(p3_project, chapter7, sizes=[25])
    shutil.rmtree(p3_project / "outputs/scaling/grade-25")
    (p3_project / RECORD).unlink()
    chapter7.demo(p3_project, ("benchtop", "demo", "--episodes", "10", "--out", "outputs/other-10"))
    config = p3_project / "outputs/scaling/mlp-25/checkpoints/last/pretrained_model/train_config.json"
    config.write_text(
        json.dumps({**json.loads(config.read_text(encoding="utf-8")), **edit}), encoding="utf-8"
    )
    chapter7.calls.clear()
    with pytest.raises(BenchtopError, match="cannot be reused for 25 demonstrations") as raised:
        experiment(p3_project, chapter7, sizes=[25])
    assert problem in raised.value.what
    assert "rm -rf outputs/scaling/mlp-25" in raised.value.fix
    assert chapter7.calls == []  # refused before its 30-episode grade


def test_a_grade_of_another_checkpoint_is_not_recorded(p3_project: Path, chapter7: Chapter7) -> None:
    def grade_names_another_checkpoint(command: Command, project: Path) -> int:
        status = chapter7(command, project)
        if command.argv[1] == "grade":
            path = project / "outputs/scaling/grade-25/results.json"
            results = load_results(path)
            policy = results.policies[0].model_copy(update={"ref": "outputs/elsewhere/pretrained_model"})
            path.write_text(
                results.model_copy(update={"policies": [policy]}).model_dump_json(), encoding="utf-8"
            )
        return status

    with pytest.raises(BenchtopError, match="has no practice grade of") as raised:
        run_experiment(p3_project, [25], runner=grade_names_another_checkpoint, say=lambda _: None)
    assert "Delete outputs/scaling/grade-25" in raised.value.fix
    assert not (p3_project / RECORD).exists()


def test_a_damaged_checkpoint_is_reported_with_its_size(p3_project: Path, chapter7: Chapter7) -> None:
    def break_the_config(command: Command) -> None:
        if command.argv[1] == "grade":
            config = (
                p3_project / "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model/train_config.json"
            )
            config.write_text("{}", encoding="utf-8")

    chapter7.before = break_the_config
    with pytest.raises(BenchtopError, match="Could not read what 25 demonstrations produced"):
        experiment(p3_project, chapter7)


def test_dry_run_prints_the_plan_and_writes_nothing(p3_project: Path, chapter7: Chapter7) -> None:
    record, lines = experiment(p3_project, chapter7, dry_run=True)
    assert chapter7.calls == []
    assert record.runs == []
    assert not (p3_project / "outputs").exists()
    shown = [line for line in lines if line.startswith("$ ")]
    assert len(shown) == 9
    assert lines[-1] == "\nDry run: nothing was run or written."


def test_grade_workers_reach_the_grade_command(p3_project: Path, chapter7: Chapter7) -> None:
    experiment(p3_project, chapter7, sizes=[25], recipe=Recipe(grade_workers=2))
    assert chapter7.calls[-1].argv[-2:] == ("--workers", "2")
    assert "--workers" not in grade_command(plan_for(25)).argv


def test_a_grade_found_without_its_record_entry_is_recorded_not_run_again(
    p3_project: Path, chapter7: Chapter7
) -> None:
    """A grade typed by hand (or a deleted record): the prediction read now came after it, so not counted."""
    experiment(p3_project, chapter7, sizes=[25])
    (p3_project / RECORD).unlink()
    chapter7.calls.clear()
    lines: list[str] = []
    later = datetime.now(UTC) + timedelta(hours=1)
    record = run_experiment(p3_project, [25], runner=chapter7, say=lines.append, clock=lambda: later)
    assert chapter7.calls == []
    assert any(
        line.startswith("Found outputs/scaling/grade-25/results.json, graded before") for line in lines
    )
    assert [run.predicted_at_utc for run in record.runs] == [later]
    measured = measure(p3_project, p3_project)
    assert measured.values == {"scaling_sizes": 1.0, "scaling_predicted": 0.0}
    assert "its prediction was read after its grade finished" in measured.notes["scaling_predicted"]


def test_a_size_whose_checkpoint_changed_since_its_grade_is_not_kept(
    p3_project: Path, chapter7: Chapter7
) -> None:
    experiment(p3_project, chapter7, sizes=[25])
    weights = p3_project / "outputs/scaling/mlp-25/checkpoints/020000/pretrained_model/model.safetensors"
    weights.write_bytes(b"trained again")
    chapter7.calls.clear()
    with pytest.raises(BenchtopError, match="25 demonstrations do not count: the weights") as raised:
        experiment(p3_project, chapter7, sizes=[25])
    assert chapter7.calls == []
    assert "Delete outputs/scaling/grade-25" in raised.value.fix


def test_a_size_trained_with_another_recipe_does_not_count(p3_project: Path, chapter7: Chapter7) -> None:
    """The checker counts only chapter 2's recipe: twenty steps instead of 20,000 earn nothing."""
    experiment(p3_project, chapter7, sizes=[25], recipe=Recipe(steps=20, batch_size=8))
    record = read_record(p3_project / RECORD)
    assert record is not None
    assert [run.steps for run in record.runs] == [20]  # the record says what was run
    assert measure(p3_project, p3_project).values == {"scaling_sizes": 0.0, "scaling_predicted": 0.0}
    tiny = measure(p3_project, p3_project, recipe=Recipe(steps=20, batch_size=8))
    assert tiny.values == {"scaling_sizes": 1.0, "scaling_predicted": 1.0}


class TestBaseline:
    def baseline(self, project: Path, chapter7: Chapter7, dataset: str = "outputs/demos-noise") -> None:
        chapter7.demo(project, ("benchtop", "demo", "--episodes", "400", "--out", "outputs/demos-noise"))
        argv = ("lerobot-train", "--policy.type=benchtop_mlp", f"--output_dir={Path(BASELINE).parents[2]}",
                f"--dataset.root={dataset}", "--steps=20000", "--batch_size=256")  # fmt: skip
        chapter7.train(project, argv)

    def test_chapter_2s_policy_is_graded_as_an_unpredicted_point(
        self, p3_project: Path, chapter7: Chapter7
    ) -> None:
        self.baseline(p3_project, chapter7)
        record, _ = experiment(p3_project, chapter7)
        assert [run.demonstrations for run in record.runs] == [25, 50, 100, 400]
        last = record.runs[-1]
        assert (last.prediction, last.predicted_at_utc) == (None, None)
        assert last.checkpoint == BASELINE
        assert last.results == "outputs/scaling/grade-400/results.json"
        assert chapter7.tools()[-1] == "benchtop grade"

    def test_a_baseline_trained_outside_the_folder_adds_no_point(
        self, p3_project: Path, chapter7: Chapter7
    ) -> None:
        self.baseline(p3_project, chapter7, dataset="../elsewhere/pp400n10")
        record, lines = experiment(p3_project, chapter7)
        assert [run.demonstrations for run in record.runs] == [25, 50, 100]
        assert any("not a dataset inside this folder" in line for line in lines)

    def test_a_baseline_without_a_config_adds_no_point(self, p3_project: Path, chapter7: Chapter7) -> None:
        self.baseline(p3_project, chapter7)
        (p3_project / BASELINE / "train_config.json").write_text("[]", encoding="utf-8")
        _, lines = experiment(p3_project, chapter7, sizes=[25])
        assert any("adds no point: " in line and "JSON object" in line for line in lines)

    def test_no_baseline_checkpoint_is_said(self, p3_project: Path, chapter7: Chapter7) -> None:
        _, lines = experiment(p3_project, chapter7, sizes=[25])
        assert lines[0].startswith(f"No finished checkpoint at {BASELINE}")
        _, lines = experiment(p3_project, chapter7, sizes=[25], baseline=None)
        assert not any("No finished checkpoint" in line for line in lines)


class TestCommands:
    def test_match_chapter_7(self) -> None:
        plan, recipe = plan_for(50), Recipe()
        assert demo_command(plan, recipe).shown == (
            "uv run benchtop demo pick_place --cameras none --episodes 50 --noise 1.0 --max-attempts 1000 "
            "--out outputs/scaling/demos-50 --repo-id local/pick_place-noise-50"
        )
        train = train_command(plan, recipe)
        assert train.env == {"OMP_NUM_THREADS": "2"}
        assert train.shown.startswith("OMP_NUM_THREADS=2 uv run lerobot-train --policy.type=benchtop_mlp ")
        assert "--dataset.root=outputs/scaling/demos-50" in train.argv
        assert "--log_freq=1000" in train.argv
        assert grade_command(plan).shown == (
            "uv run benchtop grade . --policy mlp=outputs/scaling/mlp-50/checkpoints/last/pretrained_model "
            "--suites practice --no-videos --out outputs/scaling/grade-50"
        )

    def test_a_short_recipe_logs_more_often(self) -> None:
        assert "--log_freq=5" in train_command(plan_for(25), Recipe(steps=100)).argv

    def test_subprocess_runner_runs_in_the_project_with_the_extra_environment(self, tmp_path: Path) -> None:
        code = "import os, sys; sys.exit(int(os.environ['SCALING_TEST']) + (os.getcwd() != sys.argv[1]))"
        command = Command(
            argv=(sys.executable, "-c", code, str(tmp_path)), env={"SCALING_TEST": "3"}, shown=""
        )
        assert subprocess_runner(command, tmp_path) == 3


class TestFiles:
    def test_dataset_size_reads_info_json(self, tmp_path: Path) -> None:
        assert dataset_size(tmp_path) is None
        (tmp_path / "meta").mkdir()
        (tmp_path / "meta/info.json").write_text('{"total_episodes": 2, "total_frames": 9}', encoding="utf-8")
        assert dataset_size(tmp_path) == (2, 9)
        for bad in ('{"total_episodes": "2"}', '{"total_episodes": true, "total_frames": 9}'):
            (tmp_path / "meta/info.json").write_text(bad, encoding="utf-8")
            with pytest.raises(ValueError, match="no whole total_episodes"):
                dataset_size(tmp_path)

    def test_json_larger_than_the_cap_is_not_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("benchtop_lab.scaling.evidence.MAX_JSON_BYTES", 40)
        (tmp_path / "meta").mkdir()
        (tmp_path / "meta/info.json").write_text('{"total_episodes": 2, "total_frames": 9}', encoding="utf-8")
        assert dataset_size(tmp_path) == (2, 9)
        (tmp_path / "meta/info.json").write_text('{"total_episodes": 2, "total_frames": 9}' + " " * 9)
        with pytest.raises(ValueError, match="is larger than 40 bytes"):
            dataset_size(tmp_path)

    def test_checkpoint_facts_need_the_three_fields(self, tmp_path: Path) -> None:
        (tmp_path / "train_config.json").write_text(json.dumps({"dataset": {"root": "d"}}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"no dataset\.root, steps and batch_size"):
            checkpoint_facts(tmp_path)
        (tmp_path / "train_config.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="cannot be read as JSON"):
            checkpoint_facts(tmp_path)

    def test_inside_refuses_paths_that_leave_the_folder(self, tmp_path: Path) -> None:
        assert inside(tmp_path, "outputs/a") == tmp_path / "outputs/a"
        assert inside(tmp_path, "../a") is None
        assert inside(tmp_path, "/etc") is None

    def test_same_checkpoint_follows_links(self, tmp_path: Path) -> None:
        (tmp_path / "checkpoints/020000").mkdir(parents=True)
        (tmp_path / "checkpoints/last").symlink_to("020000")
        assert same_checkpoint(tmp_path, "checkpoints/020000", "checkpoints/last")
        assert not same_checkpoint(tmp_path, "checkpoints/010000", "checkpoints/last")

    def test_measured_run_needs_the_dataset(self, p3_project: Path, chapter7: Chapter7) -> None:
        experiment(p3_project, chapter7, sizes=[25])
        shutil.rmtree(p3_project / "outputs/scaling/demos-25")
        with pytest.raises(ValueError, match=r"has no meta/info\.json"):
            measured_run(p3_project, plan_for(25), None, None)
