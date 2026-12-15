# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU recipes and the commands a notebook runs for them (S39, ADR-050)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import MetricCriterion
from benchtop_lab.notebooks import (
    DRY_RUN,
    RECIPES,
    display_command,
    get_recipe,
    merge_flags,
    plan_run,
    practice_rubric,
)
from benchtop_lab.notebooks.recipes import offline_policy, precision_flags
from benchtop_sim.tasks import TASKS

REPO: Final = Path(__file__).resolve().parents[3]


def _flag(argv: tuple[str, ...], name: str) -> str | None:
    values = [arg.partition("=")[2] for arg in argv if arg.startswith(f"{name}=")]
    assert len(values) <= 1, f"{name} given twice"
    return values[0] if values else None


def test_three_recipes_for_p4_p5_p6_with_plan_budgets() -> None:
    assert set(RECIPES) == {"p4_act_vision", "p5_diffusion", "p6_smolvla"}
    budgets = {name: recipe.budget_hours for name, recipe in RECIPES.items()}
    assert budgets == {"p4_act_vision": 4.0, "p5_diffusion": 4.0, "p6_smolvla": 6.0}  # PLAN §5
    for name, recipe in RECIPES.items():
        assert recipe.name == name
        assert recipe.demo.task in TASKS
        assert recipe.project.startswith(name[:3])
        assert "environment_state" not in recipe.demo.policy_inputs  # vision policies must look


def test_p6_is_the_only_language_recipe_and_needs_the_smolvla_extra() -> None:
    assert [n for n, r in RECIPES.items() if "language" in r.demo.policy_inputs] == ["p6_smolvla"]
    assert get_recipe("p6_smolvla").extras == ("smolvla",)


def test_unknown_recipe_says_which_exist() -> None:
    with pytest.raises(BenchtopError, match="p4_act_vision, p5_diffusion, p6_smolvla"):
        get_recipe("p9_nope")


def test_merge_flags_replaces_appends_and_removes() -> None:
    assert merge_flags(("--a=1", "--b=2"), ("--b=3", "--c=4")) == ("--a=1", "--b=3", "--c=4")
    assert merge_flags(("--a=1", "--b=2"), ("--a=",)) == ("--b=2",)
    assert merge_flags(("--a=x=y",), ()) == ("--a=x=y",)


def test_fp32_leaves_the_precision_flag_out() -> None:
    # draccus reads a bare `no` as YAML False and LeRobot rejects it (found by the S39 dry run).
    assert precision_flags("no") == ()
    assert precision_flags("fp16") == ("--accelerator.mixed_precision=fp16",)
    assert precision_flags("bf16") == ("--accelerator.mixed_precision=bf16",)


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_full_plan_on_a_t4(name: str, tmp_path: Path) -> None:
    recipe = get_recipe(name)
    plan = plan_run(recipe, tmp_path, device="cuda", precision="fp16", dry_run=False)
    compare = {
        "p5_diffusion": ["train-act"],
        "p4_act_vision": ["strip-act_front_only", "train-act_front_only"],
    }
    assert [step for step, _ in plan.steps] == ["record", "strip", "train", "grade", *compare.get(name, [])]
    assert plan.record[:4] == ("-m", "benchtop_lab", "demo", recipe.demo.task)
    assert plan.record[plan.record.index("--episodes") + 1] == str(recipe.demo.episodes)
    assert plan.record[plan.record.index("--height") + 1] == "128"
    assert _flag(plan.strip, "--operation.feature_names") == "['observation.environment_state']"
    train = plan.train
    assert train[:2] == ("-m", "lerobot.scripts.lerobot_train")
    assert _flag(train, "--policy.device") == "cuda"
    assert _flag(train, "--accelerator.mixed_precision") == "fp16"
    assert _flag(train, "--steps") == str(recipe.steps)
    assert _flag(train, "--batch_size") == str(recipe.batch_size)
    assert _flag(train, "--dataset.root") == str(plan.training_set)
    assert _flag(train, "--policy.push_to_hub") == "false"
    assert _flag(train, "--output_dir") == str(tmp_path / "train")
    assert plan.checkpoint == tmp_path / "train" / "checkpoints" / "last" / "pretrained_model"
    assert plan.grade[:4] == ("-m", "benchtop_lab", "grade", str(plan.rubric))
    assert "--episodes" not in plan.grade
    assert "--no-videos" not in plan.grade


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_dry_run_is_tiny_and_downloads_nothing(name: str, tmp_path: Path) -> None:
    recipe = get_recipe(name)
    plan = plan_run(recipe, tmp_path, device="cpu", precision="no", dry_run=True)
    assert plan.record[plan.record.index("--episodes") + 1] == str(DRY_RUN.episodes)
    assert plan.record[plan.record.index("--width") + 1] == "64"
    assert _flag(plan.train, "--steps") == "2"
    assert _flag(plan.train, "--batch_size") == "2"
    assert _flag(plan.train, "--num_workers") == "0"
    assert _flag(plan.train, "--accelerator.mixed_precision") is None
    assert _flag(plan.train, "--policy.path") is None  # no pretrained download in a dry run
    if recipe.policy[0] in {"--policy.type=act", "--policy.type=diffusion"}:
        # Both default to ImageNet weights from download.pytorch.org; the dry run must not fetch them.
        assert _flag(plan.train, "--policy.pretrained_backbone_weights") == "null"
    assert plan.grade[-3:] == ("--episodes", "1", "--no-videos")


def test_offline_policy_keeps_the_recipe_shapes(tmp_path: Path) -> None:
    diffusion = get_recipe("p5_diffusion")
    offline = offline_policy(diffusion)
    assert _flag(offline, "--policy.crop_shape") == "[112,112]"  # the memory check measures the real crop
    assert _flag(offline, "--policy.pretrained_backbone_weights") == "null"
    dry = plan_run(diffusion, tmp_path, device="cpu", precision="no", dry_run=True)
    assert _flag(dry.train, "--policy.crop_shape") == "[56,56]"  # fits the dry run's 64-pixel images


def test_p6_renames_cameras_for_smolvla_in_training_and_grading(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p6_smolvla"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    renames = json.loads(_flag(plan.train, "--rename_map") or "{}")
    assert renames == {
        "observation.images.front": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }
    assert json.loads(plan.grade[plan.grade.index("--rename-map") + 1]) == renames
    assert _flag(plan.train, "--policy.path") == "lerobot/smolvla_base"
    assert _flag(plan.train, "--policy.load_vlm_weights") == "false"  # fp32 VLM, not bf16 (no bf16 on a T4)
    dry = plan_run(get_recipe("p6_smolvla"), tmp_path, device="cpu", precision="no", dry_run=True)
    assert _flag(dry.train, "--policy.type") == "smolvla"
    # A fresh policy takes the dataset's names; LeRobot refuses --rename_map without a checkpoint.
    assert _flag(dry.train, "--rename_map") is None
    assert "--rename-map" not in dry.grade


@pytest.mark.parametrize(("dry_run", "size"), [(False, (128, 128)), (True, (64, 64))])
@pytest.mark.parametrize("name", sorted(RECIPES))
def test_practice_rubric_is_valid_and_matches_the_run(
    name: str, dry_run: bool, size: tuple[int, int], tmp_path: Path
) -> None:
    recipe = get_recipe(name)
    plan = plan_run(recipe, tmp_path, device="cpu", precision="no", dry_run=dry_run)
    plan.rubric.parent.mkdir(parents=True, exist_ok=True)
    plan.rubric.write_text(practice_rubric(plan), encoding="utf-8")
    rubric = load_rubric(plan.rubric)
    assert rubric.project == recipe.project
    assert rubric.task == recipe.demo.task
    assert tuple(rubric.image_size) == size
    assert list(rubric.policy_inputs) == list(recipe.demo.policy_inputs)
    assert [(s.id, s.split, s.episodes) for s in rubric.suites] == [("nominal", "val", 30)]
    criterion = rubric.grades.pass_[0]
    assert isinstance(criterion, MetricCriterion)
    assert criterion.value == recipe.pass_bar


def test_display_command_reads_like_a_terminal() -> None:
    assert display_command(("-m", "benchtop_lab", "demo", "sort")) == "benchtop demo sort"
    assert display_command(("-m", "lerobot.scripts.lerobot_train", "--a=b c")) == "lerobot-train '--a=b c'"
    assert display_command(("-m", "other.module")) == "python -m other.module"
    assert display_command(("script.py",)) == "python script.py"


def _without(argv: tuple[str, ...], *names: str) -> list[str]:
    return [arg for arg in argv if arg.partition("=")[0] not in names]


def test_p5_trains_act_on_the_same_training_set_for_the_comparison(tmp_path: Path) -> None:
    recipe = get_recipe("p5_diffusion")
    comparison = recipe.comparison
    assert comparison is not None
    assert (recipe.hand_in, comparison.policy_id) == ("diffusion", "act")  # P5's rubric policy ids
    rubric = load_rubric(REPO / "projects" / recipe.project / "rubric.yaml")
    assert set(rubric.policies) == {recipe.hand_in, comparison.policy_id}
    # ADR-056 / chapter 5: P4's recipe for ACT from two cameras, unchanged.
    p4 = get_recipe("p4_act_vision")
    assert comparison.policy == p4.policy
    assert (comparison.steps, comparison.batch_size) == (p4.steps, p4.batch_size)
    plan = plan_run(recipe, tmp_path, device="cuda", precision="fp16", dry_run=False)
    assert plan.compare_step == "train-act"
    act = plan.compare
    assert act[:2] == ("-m", "lerobot.scripts.lerobot_train")
    assert _flag(act, "--policy.type") == "act"
    assert _flag(act, "--steps") == "40000"
    assert _flag(act, "--batch_size") == "32"
    assert _flag(act, "--output_dir") == str(tmp_path / "train-act")
    assert _flag(act, "--job_name") == "p5_act"
    assert plan.compare_checkpoint == tmp_path / "train-act" / "checkpoints" / "last" / "pretrained_model"
    # Only the policy and its loop differ: same data, device, precision, seed, workers, no upload.
    loop = ("--steps", "--batch_size", "--log_freq", "--save_freq", "--output_dir", "--job_name")
    policy_keys = {flag.partition("=")[0] for flag in (*recipe.policy, *comparison.policy)}
    assert _without(act, *loop, *policy_keys) == _without(plan.train, *loop, *policy_keys)
    assert plan.hand_in == {"diffusion": plan.checkpoint, "act": plan.compare_checkpoint}
    assert plan.bundle == tmp_path / "checkpoints.zip"


def test_p5_without_the_comparison_trains_and_hands_in_diffusion_only(tmp_path: Path) -> None:
    plan = plan_run(
        get_recipe("p5_diffusion"), tmp_path, device="cuda", precision="fp16", dry_run=False, compare=False
    )
    assert [step for step, _ in plan.steps] == ["record", "strip", "train", "grade"]
    assert (plan.compare_step, plan.compare, plan.compare_checkpoint) == (None, (), None)
    assert plan.hand_in == {"diffusion": plan.checkpoint}
    assert plan.bundle == tmp_path / "checkpoints.zip"


def test_p5_comparison_dry_run_is_tiny_and_downloads_nothing(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cpu", precision="no", dry_run=True)
    assert _flag(plan.compare, "--steps") == "2"
    assert _flag(plan.compare, "--batch_size") == "2"
    assert _flag(plan.compare, "--num_workers") == "0"
    assert _flag(plan.compare, "--policy.pretrained_backbone_weights") == "null"
    assert _flag(plan.compare, "--accelerator.mixed_precision") is None


@pytest.mark.parametrize("name", ["p6_smolvla"])
def test_recipes_without_a_comparison_are_unchanged(name: str, tmp_path: Path) -> None:
    recipe = get_recipe(name)
    assert recipe.comparison is None
    assert recipe.hand_in == ""
    plan = plan_run(recipe, tmp_path, device="cuda", precision="fp16", dry_run=False)
    assert (plan.compare_step, plan.compare, plan.bundle, plan.hand_in) == (None, (), None, {})


def test_p4_trains_its_ablation_on_the_training_set_without_the_wrist_camera(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p4_act_vision"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    assert plan.compare_set == tmp_path / "data" / "act_front_only"
    strip = plan.compare_strip
    assert strip[:2] == ("-m", "lerobot.scripts.lerobot_edit_dataset")
    assert _flag(strip, "--root") == str(plan.training_set)  # from the pose-free set, not the recording
    assert _flag(strip, "--repo_id") == "local/p4_act_vision-train"
    assert _flag(strip, "--new_root") == str(plan.compare_set)
    assert _flag(strip, "--new_repo_id") == "local/p4_act_vision-act_front_only"
    assert _flag(strip, "--operation.feature_names") == "['observation.images.wrist']"
    train, other = plan.train, plan.compare
    assert _flag(other, "--dataset.root") == str(plan.compare_set)
    assert _flag(other, "--dataset.repo_id") == "local/p4_act_vision-act_front_only"
    assert _flag(other, "--output_dir") == str(tmp_path / "train-act_front_only")
    assert _flag(other, "--job_name") == "p4_act_front_only"
    # Everything else is the same recipe: an ablation changes one thing.
    changed = {"--dataset.repo_id", "--dataset.root", "--output_dir", "--job_name"}
    assert [a for a in train if a.split("=")[0] not in changed] == [
        a for a in other if a.split("=")[0] not in changed
    ]
    assert plan.hand_in == {
        "act_vision": plan.checkpoint,
        "act_front_only": tmp_path / "train-act_front_only" / "checkpoints" / "last" / "pretrained_model",
    }


def test_a_comparison_without_dropped_cameras_has_no_strip_step(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    assert (plan.compare_strip, plan.compare_set) == ((), None)
    assert _flag(plan.compare, "--dataset.root") == str(plan.training_set)
    assert [name for name, _ in plan.compare_steps] == ["train-act"]
    off = plan_run(
        get_recipe("p4_act_vision"), tmp_path, device="cuda", precision="fp16", dry_run=False, compare=False
    )
    assert off.compare_steps == []
    assert [name for name, _ in off.steps] == ["record", "strip", "train", "grade"]
