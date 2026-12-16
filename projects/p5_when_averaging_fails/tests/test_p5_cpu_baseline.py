# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P5's CPU baseline (S52x, ADR-064 §6) is recorded as it was run, with chapter 5's CPU-path settings.

`reference/cpu-baseline/run.json` records the two `lerobot-train` runs: their config files, steps, times,
losses and every checkpoint file's SHA-256. The config files must hold exactly the policy flags of
chapter 5's CPU commands (only the number of steps is the run's own choice, as chapter 5 tells learners),
and the checkpoint hash must be the grader's (`benchtop_grade.policy_spec`) over the listed files, so a
graded `results.json` can be matched to the run that made it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Final

import pytest

from benchtop_grade.documents import load_results, load_rubric
from benchtop_grade.models.criteria import ReflectionCriterion
from benchtop_grade.scoring import evaluate_grade
from benchtop_grade.submission import read_submission
from benchtop_grade.verify import static_findings

PROJECT: Final = Path(__file__).resolve().parents[1]
RECORD: Final = PROJECT / "reference" / "cpu-baseline"
CHAPTER_5: Final = PROJECT / "lesson" / "05-train-both.md"
RUBRIC: Final = PROJECT / "rubric.yaml"
SOLUTION: Final = PROJECT / "solution" / "reflections.md"
POLICIES: Final = ("diffusion", "act")
SHA256: Final = re.compile(r"[0-9a-f]{64}")

# S52x recorded the training run first; the grade-record tests wait for `results.json` (see PROGRESS).
graded = pytest.mark.skipif(
    not (RECORD / "results.json").is_file(), reason="S52x: the official grade is not recorded yet"
)


def _json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _run() -> dict[str, Any]:
    return _json(RECORD / "run.json")


def _cpu_commands() -> dict[str, list[str]]:
    """Chapter 5's CPU-path `lerobot-train` commands, as argument lists keyed by policy type."""
    text = CHAPTER_5.read_text(encoding="utf-8")
    block = text[text.index("## The CPU path") :]
    block = block[block.index("```bash") + len("```bash") : block.index("```\n", block.index("```bash") + 7)]
    commands: dict[str, list[str]] = {}
    for line in block.replace("\\\n", " ").splitlines():
        args = shlex.split(line)
        if args[:3] == ["uv", "run", "lerobot-train"]:
            kind = next(a.split("=", 1)[1] for a in args if a.startswith("--policy.type="))
            commands[kind] = args[3:]
    return commands


def _flags(args: list[str], prefix: str) -> dict[str, str]:
    return {
        key.removeprefix(prefix): value
        for key, value in (arg.split("=", 1) for arg in args if arg.startswith(prefix))
    }


def _value(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _tree_sha256(files: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + files[name].encode() + b"\n")
    return digest.hexdigest()


def test_the_record_lists_both_policies_with_their_configs() -> None:
    run = _run()
    assert tuple(run["policies"]) == POLICIES
    for record in run["policies"].values():
        assert (RECORD / record["config"]).is_file()
        assert f"--config_path=outputs/cfg/{record['config']}" in record["command"]


def test_chapter_5_has_one_cpu_command_per_policy() -> None:
    assert set(_cpu_commands()) == set(POLICIES)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_config_holds_chapter_5s_policy_flags(policy: str) -> None:
    record = _run()["policies"][policy]
    config = _json(RECORD / record["config"])["policy"]
    wanted = {key: _value(value) for key, value in _flags(_cpu_commands()[policy], "--policy.").items()}
    assert config == wanted


@pytest.mark.parametrize("policy", POLICIES)
def test_the_command_keeps_chapter_5s_data_seed_batch_and_folders(policy: str) -> None:
    record = _run()["policies"][policy]
    chapter = _flags(_cpu_commands()[policy], "--")
    ran = _flags(shlex.split(record["command"]), "--")
    for key in ("dataset.repo_id", "dataset.root", "batch_size", "seed", "output_dir", "job_name"):
        assert ran[key] == chapter[key], key
    assert int(ran["steps"]) == record["steps"] <= int(chapter["steps"])
    assert int(ran["batch_size"]) == record["batch_size"]
    assert int(ran["seed"]) == record["seed"]


@pytest.mark.parametrize("policy", POLICIES)
def test_the_checkpoint_hash_is_the_graders_over_the_listed_files(policy: str) -> None:
    record = _run()["policies"][policy]
    files: dict[str, str] = record["checkpoint_files"]
    assert {"config.json", "model.safetensors"} <= set(files)
    assert all(SHA256.fullmatch(digest) for digest in files.values())
    assert record["checkpoint_sha256"] == _tree_sha256(files)


def test_the_tree_hash_matches_the_graders_function(tmp_path: Path) -> None:
    from benchtop_grade.policy_spec import _tree_sha256 as graders

    (tmp_path / "sub").mkdir()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sub" / "model.safetensors").write_bytes(b"\x00weights")
    files = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    assert _tree_sha256(files) == graders(tmp_path)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_run_finished_and_its_loss_fell(policy: str) -> None:
    record = _run()["policies"][policy]
    assert record["train_seconds"] > 0
    losses = [point["loss"] for point in record["loss"]]
    assert len(losses) >= 2
    assert losses[-1] < losses[0]


def test_the_demonstrations_are_chapter_5s() -> None:
    demos = _run()["demonstrations"]
    chapter = CHAPTER_5.read_text(encoding="utf-8")
    command = " ".join(demos["command"].split())
    assert command in " ".join(chapter.replace("\\\n", " ").split())
    assert demos["episodes"] == 200 == sum(demos["routes"].values())


def _suite(results: dict[str, Any], policy: str) -> dict[str, Any]:
    record = next(p for p in results["policies"] if p["id"] == policy)
    found: dict[str, Any] = next(s for s in record["suites"] if s["suite_id"] == "nominal")
    return found


@graded
def test_the_recorded_grade_stands_with_the_current_grader_and_rubric() -> None:
    """Same rubric file, seeds and task versions; every metric criterion re-evaluates the same."""
    results = load_results(RECORD / "results.json")
    assert static_findings(results, load_rubric(RUBRIC), RUBRIC) == []
    assert results.official
    assert [policy.id for policy in results.policies] == list(POLICIES)
    assert all(suite.n == 100 for policy in results.policies for suite in policy.suites)


@graded
@pytest.mark.parametrize("policy", POLICIES)
def test_the_graded_checkpoint_is_the_recorded_training_run(policy: str) -> None:
    graded = next(p for p in load_results(RECORD / "results.json").policies if p.id == policy)
    record = _run()["policies"][policy]
    assert graded.checkpoint_sha256 == record["checkpoint_sha256"]
    output_dir = _flags(shlex.split(record["command"]), "--")["output_dir"]
    assert graded.ref == f"{output_dir}/checkpoints/last/pretrained_model"


@graded
def test_the_solution_hand_in_gets_the_recorded_grade(tmp_path: Path) -> None:
    """The graded run used the solution's reflections; re-scoring them with the recorded results agrees."""
    shutil.copy(SOLUTION, tmp_path / "reflections.md")
    rubric = load_rubric(RUBRIC)
    results = load_results(RECORD / "results.json")
    submission = read_submission(tmp_path, rubric, read_checks_file=False)
    grade = evaluate_grade(rubric, results.policies, submission)
    assert grade.level == results.grade.level
    assert [c.met for c in grade.criteria] == [c.met for c in results.grade.criteria]


@graded
def test_without_reflections_no_level_above_the_measured_bars_is_given(tmp_path: Path) -> None:
    """Adversarial: the reflections criteria are real; an empty hand-in loses every one of them."""
    rubric = load_rubric(RUBRIC)
    results = load_results(RECORD / "results.json")
    submission = read_submission(tmp_path, rubric, read_checks_file=False)
    grade = evaluate_grade(rubric, results.policies, submission)
    reflections = [c for c in grade.criteria if isinstance(c.criterion, ReflectionCriterion)]
    assert len(reflections) == 2
    assert not any(c.met for c in reflections)
    assert grade.level in {"fail", "pass"}


@graded
def test_the_recorded_terminal_output_is_the_recorded_grade() -> None:
    """`grade.txt` is the output of the command that wrote `results.json`, not an older run."""
    text = (RECORD / "grade.txt").read_text(encoding="utf-8")
    results = _json(RECORD / "results.json")
    for policy in POLICIES:
        suite = _suite(results, policy)
        row = rf"^{policy}\s+nominal\s+{suite['successes']}/{suite['n']}\s"
        assert re.search(row, text, re.MULTILINE), policy
    assert not re.search(r"[ \t]$", text, re.MULTILINE), "trailing spaces are removed"


@graded
def test_the_recorded_mode_coverage_is_the_tools_reading_of_the_grade() -> None:
    spec = importlib.util.spec_from_file_location("p5_mode_coverage_cpu", PROJECT / "mode_coverage.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    report = module.format_report(module.from_results(load_results(RECORD / "results.json")))
    assert report == (RECORD / "mode-coverage.txt").read_text(encoding="utf-8")


@graded
def test_the_readme_reports_every_criterion_as_measured() -> None:
    """README's table lists each criterion of the recorded grade, in order, met or not met as measured."""
    text = (RECORD / "README.md").read_text(encoding="utf-8")
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in text.splitlines()
        if re.match(r"^\| (Pass|Merit|Distinction) \|", line)
    ]
    criteria = load_results(RECORD / "results.json").grade.criteria
    assert len(rows) == len(criteria)
    for row, criterion in zip(rows, criteria, strict=True):
        assert row[0].lower() == criterion.level
        assert row[-1] == ("met" if criterion.met else "**not met**")


@pytest.mark.parametrize("policy", POLICIES)
def test_the_segments_chain_from_zero_to_the_last_step(policy: str) -> None:
    """Each resumed segment starts at the previous one's last save; stopped steps are counted as discarded."""
    record = _run()["policies"][policy]
    segments = record["segments"]
    assert segments[0]["resumed_from_step"] == 0
    for before, after in itertools.pairwise(segments):
        assert after["resumed_from_step"] == before["saved_step"]
        assert not before["finished"]
    assert segments[-1]["finished"]
    assert segments[-1]["saved_step"] == record["steps"]
    for segment in segments:
        assert segment["discarded_steps"] == segment["last_step_reached"] - segment["saved_step"] >= 0
        assert segment["seconds"] > 0
    assert record["train_seconds"] == sum(segment["seconds"] for segment in segments)
    assert record["discarded_steps"] == sum(segment["discarded_steps"] for segment in segments)
    assert (record["started"], record["ended"]) == (segments[0]["started"], segments[-1]["ended"])


def test_chapter_5_quotes_the_recorded_steps_and_hours() -> None:
    chapter = " ".join(CHAPTER_5.read_text(encoding="utf-8").split())
    policies = _run()["policies"]
    diffusion, act = policies["diffusion"], policies["act"]
    assert f"Diffusion Policy for {diffusion['steps']:,} steps and ACT for {act['steps']:,}," in chapter
    assert f"trained for {diffusion['steps']:,} and {act['steps']:,} steps" in chapter
    hours = [f"{record['train_seconds'] / 3600:.1f} hours" for record in (diffusion, act)]
    assert f"{hours[0]} of wall-clock time for Diffusion Policy and {hours[1]} for ACT" in chapter
