# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The notebook's official grade: finding the project, the hand-in folder and the grade command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest
import yaml

from benchtop_core.errors import BenchtopError
from benchtop_lab.notebooks import get_recipe, plan_run
from benchtop_lab.notebooks.official import (
    CLONE,
    find_project,
    has_answers,
    plan_official_grade,
    prepare_official_grade,
)

if TYPE_CHECKING:
    from benchtop_lab.notebooks.recipes import RunPlan

ROOT: Final = Path(__file__).resolve().parents[3]
P6: Final = ROOT / "projects" / "p6_language_in_the_loop"


def _plan(tmp_path: Path, *, dry_run: bool) -> RunPlan:
    recipe = get_recipe("p6_smolvla")
    if dry_run:
        return plan_run(recipe, tmp_path / "run", device="cpu", precision="no", dry_run=True)
    return plan_run(recipe, tmp_path / "run", device="cuda", precision="fp16", dry_run=False)


def _flag(argv: tuple[str, ...], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def _fake_checkpoint(plan: RunPlan) -> None:
    plan.checkpoint.mkdir(parents=True)
    (plan.checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (plan.checkpoint / "model.safetensors").write_bytes(b"weights")


def test_find_project_prefers_the_hosted_clone_then_the_repository(tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    (clone / "projects" / "p6_language_in_the_loop").mkdir(parents=True)
    (clone / "projects" / "p6_language_in_the_loop" / "rubric.yaml").write_text("x", encoding="utf-8")
    found = find_project("p6_language_in_the_loop", roots=[clone, ROOT])  # in the order given
    assert found == clone / "projects" / "p6_language_in_the_loop"
    assert find_project("p6_language_in_the_loop", roots=[tmp_path / "missing", ROOT]) == P6
    assert CLONE.name == "benchtop-lab"


def test_find_project_by_default_prefers_the_installed_repository_to_a_stale_clone() -> None:
    assert find_project("p6_language_in_the_loop") == P6


def test_a_missing_project_says_where_it_looked_and_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError) as error:
        find_project("p6_language_in_the_loop", roots=[tmp_path])
    assert "not found" in error.value.what
    assert "tools/notebooks.py run" in error.value.fix


@pytest.mark.parametrize(
    ("text", "answered"),
    [
        ((P6 / "starter" / "reflections.md").read_text(encoding="utf-8"), False),
        ("## predictions\n\n## architecture\n", False),
        ("", False),
        ((P6 / "solution" / "reflections.md").read_text(encoding="utf-8"), True),
        ("## predictions\n\nRed first.\n", True),
    ],
)
def test_has_answers_ignores_headings_and_comments(text: str, answered: bool) -> None:
    assert has_answers(text) is answered


def test_full_plan_grades_the_hand_in_on_the_gpu_with_the_renames(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    assert grade.folder == plan.root / "hand-in" / "p6_language_in_the_loop"
    assert grade.checkpoint == grade.folder / "outputs" / "smolvla"
    assert grade.report == grade.folder / "outputs" / "benchtop" / "grade" / "p6_language_in_the_loop"
    command = grade.command
    assert command[:4] == ("-m", "benchtop_lab", "grade", str(grade.folder))
    assert _flag(command, "--policy") == f"smolvla={grade.checkpoint}"
    assert _flag(command, "--device") == "cuda"
    assert json.loads(_flag(command, "--rename-map") or "{}") == {
        "observation.images.front": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }
    assert "--episodes" not in command, "the official grade runs the rubric's 100 episodes per suite"
    assert "--no-videos" not in command, "the report card films failures"


def test_dry_run_plan_is_a_one_episode_practice_on_the_cpu(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=True)
    command = plan_official_grade(plan, source=P6, policy="smolvla").command
    assert _flag(command, "--device") == "cpu"
    assert _flag(command, "--episodes") == "1"
    assert "--no-videos" in command
    assert "--rename-map" not in command, "the dry run's untrained SmolVLA keeps the dataset's names"


def test_prepare_copies_rubric_reflections_and_checkpoint(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    prepare_official_grade(grade, plan, reflections="## predictions\n\nRed.\n")
    assert (grade.folder / "rubric.yaml").read_bytes() == (P6 / "rubric.yaml").read_bytes()
    assert (grade.folder / "reflections.md").read_text(encoding="utf-8") == "## predictions\n\nRed.\n"
    assert (grade.checkpoint / "model.safetensors").read_bytes() == b"weights"
    assert plan.checkpoint.is_dir(), "the run keeps its own checkpoint"


def test_a_second_prepare_keeps_the_hand_in_and_writes_the_new_reflections(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    prepare_official_grade(grade, plan, reflections="before")
    episodes = grade.report / "episodes" / "kept.jsonl"
    episodes.parent.mkdir(parents=True)
    episodes.write_text("{}", encoding="utf-8")
    prepare_official_grade(grade, plan, reflections="after")
    assert (grade.folder / "reflections.md").read_text(encoding="utf-8") == "after"
    assert episodes.is_file(), "a second grade reuses the finished episodes"


def test_a_retrained_checkpoint_is_refused_with_how_to_start_over(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    prepare_official_grade(grade, plan, reflections="")
    (plan.checkpoint / "model.safetensors").write_bytes(b"retrained")
    with pytest.raises(BenchtopError) as error:
        prepare_official_grade(grade, plan, reflections="")
    assert "different checkpoint" in error.value.what
    assert "shutil.rmtree" in error.value.fix
    assert (grade.checkpoint / "model.safetensors").read_bytes() == b"weights"


def test_a_dry_run_rubric_grades_at_the_dry_run_image_size(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=True)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    prepare_official_grade(grade, plan, reflections="")
    copied = yaml.safe_load((grade.folder / "rubric.yaml").read_text(encoding="utf-8"))
    original = yaml.safe_load((P6 / "rubric.yaml").read_text(encoding="utf-8"))
    assert copied["image_size"] == [64, 64]
    assert {k: v for k, v in copied.items() if k != "image_size"} == {
        k: v for k, v in original.items() if k != "image_size"
    }


def test_prepare_refuses_without_a_trained_checkpoint(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    with pytest.raises(BenchtopError) as error:
        prepare_official_grade(grade, plan, reflections="")
    assert "section 6" in error.value.fix
    assert not grade.folder.exists()


def test_a_rubric_without_a_one_line_image_size_is_refused_in_a_dry_run(tmp_path: Path) -> None:
    source = tmp_path / "project"
    source.mkdir()
    text = (
        (P6 / "rubric.yaml")
        .read_text(encoding="utf-8")
        .replace("image_size: [128, 128]", "image_size:\n  - 128\n  - 128")
    )
    (source / "rubric.yaml").write_text(text, encoding="utf-8")
    plan = _plan(tmp_path, dry_run=True)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=source, policy="smolvla")
    with pytest.raises(BenchtopError) as error:
        prepare_official_grade(grade, plan, reflections="")
    assert "image size" in error.value.what
    assert not grade.checkpoint.exists()


def test_a_copy_cut_off_part_way_is_redone_not_mistaken_for_a_retrained_checkpoint(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    partial = grade.checkpoint.with_name(".smolvla.partial")
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{", encoding="utf-8")  # half written
    prepare_official_grade(grade, plan, reflections="")
    assert (grade.checkpoint / "model.safetensors").read_bytes() == b"weights"
    assert (grade.checkpoint / "config.json").read_text(encoding="utf-8") == "{}"
    assert not partial.exists()
    prepare_official_grade(grade, plan, reflections="again")  # the same checkpoint: no error


def test_a_checkpoint_with_a_file_of_the_same_size_but_other_bytes_is_refused(tmp_path: Path) -> None:
    plan = _plan(tmp_path, dry_run=False)
    _fake_checkpoint(plan)
    grade = plan_official_grade(plan, source=P6, policy="smolvla")
    prepare_official_grade(grade, plan, reflections="")
    (plan.checkpoint / "model.safetensors").write_bytes(b"WEIGHTS")
    with pytest.raises(BenchtopError, match="different checkpoint"):
        prepare_official_grade(grade, plan, reflections="")
