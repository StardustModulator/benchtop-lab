# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`calibration_evidence.py adopt`: a GPU notebook's record as calibration evidence (S40, ADR-051)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import calibration_evidence as ce
import gpu_runs as gr
from benchtop_lab.notebooks import display_command, get_recipe, plan_measurement, plan_run

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("/kaggle/working/benchtop/p5_diffusion")


def _commands(**overrides: str) -> dict[str, str]:
    plan = plan_run(get_recipe("p5_diffusion"), RUN, device="cuda", precision="fp16", dry_run=False)
    commands = {name: display_command(argv) for name, argv in plan.steps}
    commands["exam"] = display_command(plan_measurement(plan).command)
    return commands | overrides


def _record(**changes: Any) -> dict[str, Any]:
    """A full P5 run on a T4, recipe unchanged, whose exam graded the committed rubric officially."""
    rubric = ROOT / "baselines" / "calibration" / "rubrics" / "p5-exam100.yaml"
    criteria = [
        {"level": level, "criterion": {}, "met": True, "observed": value, "detail": "d"}
        for level, value in (("pass", 0.71), ("merit", 0.42), ("merit", 0.58))
    ]
    exam = {
        "grade": {"level": "merit", "criteria": criteria},
        "suites": {"nominal": {"episodes": 100, "successes": 80, "rate": 0.8, "lb95": 0.7112}},
        "official": True,
        "rubric_sha256": hashlib.sha256(rubric.read_bytes()).hexdigest(),
        "seed_list_sha256": "b" * 64,
        "exam_salt": "p5_when_averaging_fails",
    }
    record: dict[str, Any] = {
        "schema_version": 1,
        "recipe": "p5_diffusion",
        "dry_run": False,
        "platform": "kaggle",
        "created": "2026-12-06T10:00:00+00:00",
        "accelerator": {"device": "cuda", "name": "Tesla T4"},
        "precision": "fp16",
        "commands": _commands(),
        "exam": exam,
    }
    for key, value in changes.items():
        target, _, field_name = key.rpartition(".")
        (record[target] if target else record)[field_name] = value
    return record


def test_a_full_official_run_of_the_recipe_can_calibrate() -> None:
    assert gr.record_problems(_record(), ROOT) == []
    assert gr.recipe_problems(_record()) == []
    references = dict(gr.evidence_references(_record(), "../gpu/runs/r.json"))
    assert references["nominal: lower bound"] == "../gpu/runs/r.json#/exam/suites/nominal/lb95"
    assert references["merit criterion 2: observed"] == "../gpu/runs/r.json#/exam/grade/criteria/2/observed"


def test_a_criterion_without_a_measured_value_is_flagged_in_the_references() -> None:
    record = _record()
    record["exam"]["grade"]["criteria"][1]["observed"] = None
    assert "merit criterion 1: observed (none measured)" in dict(gr.evidence_references(record, "r.json"))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dry_run": True}, "CPU dry run"),
        ({"accelerator": {"device": "cpu"}}, "CUDA GPU"),
        ({"platform": "../../etc"}, "platform '../../etc' is not one of kaggle, colab, local"),
        ({"created": "yesterday"}, "not an ISO 8601 time"),
        ({"exam.official": False}, "practice, not official"),
        ({"exam.rubric_sha256": "0" * 64}, "different rubric"),
        ({"exam.exam_salt": "p3_first_policy"}, "exam seeds were not p5_when_averaging_fails's"),
        ({"exam.suites": {"nominal": {"episodes": 30}}}, "30 episodes graded, the rubric asks for 100"),
        ({"exam.grade": {"criteria": []}}, "criteria are not the rubric's (0 vs 3)"),
        ({"exam": None}, "MEASURE = True"),
        ({"recipe": "p9_x"}, "has no reference measurement"),
        ({"schema_version": 2}, "not notebook-run.json version 1"),
    ],
)
def test_a_record_that_cannot_calibrate_says_why(changes: dict[str, Any], message: str) -> None:
    problems = gr.record_problems(_record(**changes), ROOT)
    assert any(message in problem for problem in problems), problems


def test_criteria_in_another_order_than_the_rubric_s_are_refused() -> None:
    record = _record()
    record["exam"]["grade"]["criteria"].reverse()
    assert any("criteria are not the rubric's" in p for p in gr.record_problems(record, ROOT))


@pytest.mark.parametrize(
    ("commands", "message"),
    [
        ({"train": _commands()["train"].replace("--steps=50000", "--steps=5000")}, "the train step ran"),
        ({"record": _commands()["record"].replace("--episodes 200", "--episodes 50")}, "the record step ran"),
        ({"exam": _commands()["exam"] + " --episodes 10"}, "the exam step ran"),
        (
            {"train-act": _commands()["train-act"].replace("--steps=40000", "--steps=400")},
            "the train-act step ran",
        ),
        ({"record": "benchtop demo obstacle_place"}, "has no --out RUN/data/recorded"),
    ],
)
def test_a_changed_recipe_is_reported(commands: dict[str, str], message: str) -> None:
    problems = gr.recipe_problems(_record(commands=_commands(**commands)))
    assert any(message in problem for problem in problems), problems


def test_a_run_without_the_comparison_training_is_still_the_recipe() -> None:
    commands = _commands()
    assert "train-act" in commands  # ADR-062: P5 trains ACT after the record
    del commands["train-act"]  # COMPARE = False
    assert gr.recipe_problems(_record(commands=commands)) == []


def test_an_unknown_precision_cannot_rebuild_the_commands() -> None:
    assert gr.recipe_problems(_record(precision="fp8")) == ["precision 'fp8' is not one of fp16, bf16, no"]


def test_adopt_keeps_a_good_record_and_refuses_a_bad_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)  # the committed rubrics are found from the repository root
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_record()), encoding="utf-8")
    bad.write_text(json.dumps(_record(dry_run=True)), encoding="utf-8")
    out = tmp_path / "runs" / "p5.json"
    assert ce.main(["adopt", str(good), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == _record()
    assert "#/exam/suites/nominal/lb95" in capsys.readouterr().out
    assert ce.main(["adopt", str(good), "--out", str(out)]) == 1, "never overwrite adopted evidence"
    assert "exists already" in capsys.readouterr().out
    assert ce.main(["adopt", str(bad), "--out", str(tmp_path / "b.json")]) == 1
    assert "CPU dry run" in capsys.readouterr().out
    assert not (tmp_path / "b.json").exists()


def test_adopt_names_the_kept_record_after_recipe_date_and_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(gr, "GPU_RUNS", tmp_path / "runs")
    path = tmp_path / "notebook-run.json"
    path.write_text(json.dumps(_record()), encoding="utf-8")
    assert ce.main(["adopt", str(path)]) == 0
    assert (tmp_path / "runs" / "p5_diffusion-2026-12-06-kaggle.json").is_file()


def test_a_changed_recipe_is_kept_only_with_a_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    halved = _commands(train=_commands()["train"].replace("--batch_size=64", "--batch_size=32"))
    path = tmp_path / "notebook-run.json"
    path.write_text(json.dumps(_record(commands=halved)), encoding="utf-8")
    out = tmp_path / "kept.json"
    assert ce.main(["adopt", str(path), "--out", str(out)]) == 1
    assert "--accept-changes" in capsys.readouterr().out
    assert not out.exists()
    assert ce.main(["adopt", str(path), "--out", str(out), "--accept-changes", "T4 ran out of memory"]) == 0
    kept = json.loads(out.read_text(encoding="utf-8"))["accepted_changes"]
    assert kept["why"] == "T4 ran out of memory"
    assert len(kept["differences"]) == 1
    assert "the train step ran" in kept["differences"][0]


@pytest.mark.parametrize("content", [None, "{not json", "[1, 2]"])
def test_adopt_explains_an_unreadable_record(
    content: str | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "notebook-run.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert ce.main(["adopt", str(path)]) == 1
    out = capsys.readouterr().out
    assert str(path) in out
    assert "cannot read" in out or "not a notebook-run.json" in out


def _p4_record(**overrides: str) -> dict[str, Any]:
    plan = plan_run(get_recipe("p4_act_vision"), Path("/kaggle/working/p4"), device="cuda", precision="fp16",
                    dry_run=False)  # fmt: skip
    commands = {name: display_command(argv) for name, argv in plan.steps}
    commands["exam"] = display_command(plan_measurement(plan).command)
    return {"recipe": "p4_act_vision", "precision": "fp16", "commands": commands | overrides}


def test_p4s_ablation_steps_are_checked_together_once_either_ran() -> None:
    record = _p4_record()
    assert {"strip-act_front_only", "train-act_front_only"} <= set(record["commands"])  # ADR-063
    assert gr.recipe_problems(record) == []
    changed = record["commands"]["strip-act_front_only"].replace(
        "observation.images.wrist", "observation.state"
    )
    problems = gr.recipe_problems(_p4_record(**{"strip-act_front_only": changed}))
    assert any("the strip-act_front_only step ran" in problem for problem in problems), problems
    half = _p4_record()
    del half["commands"]["train-act_front_only"]  # stripped but never trained: not the recipe
    assert any("train-act_front_only" in problem for problem in gr.recipe_problems(half))
    off = _p4_record()
    del off["commands"]["strip-act_front_only"], off["commands"]["train-act_front_only"]  # COMPARE = False
    assert gr.recipe_problems(off) == []
