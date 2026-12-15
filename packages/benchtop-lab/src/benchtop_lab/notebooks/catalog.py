# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The GPU reference recipes for P4–P6 as data (S39, ADR-050; P5's comparison, ADR-064).

A recipe names the demonstrations to record, the LeRobot policy and its flags, the training loop's size and
the practice grade's bar; `benchtop_lab.notebooks.recipes.plan_run` turns one into commands. Every number is
provisional until a reference run is measured on a T4 (PLAN §5, D2, ADR-051).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from benchtop_core.errors import BenchtopError

__all__ = ["RECIPES", "Comparison", "DemoSpec", "GpuRecipe", "get_recipe"]


@dataclass(frozen=True)
class DemoSpec:
    """The demonstrations a recipe trains on, recorded by `benchtop demo`.

    Attributes:
        task: The Benchtop task.
        episodes: Successful episodes to keep.
        cameras: Cameras to record.
        height: Image height in pixels.
        width: Image width in pixels.
        noise_deg: DART-style action noise while recording (ADR-048), degrees; 0 for clean demonstrations.
        policy_inputs: What the policy and its rubric may use (`state`, `front`, `wrist`, `language`).
    """

    task: str
    episodes: int
    cameras: tuple[str, ...] = ("front", "wrist")
    height: int = 128
    width: int = 128
    noise_deg: float = 1.0
    policy_inputs: tuple[str, ...] = ("state", "front", "wrist")


@dataclass(frozen=True)
class Comparison:
    """A second policy a recipe trains on the same training set, for a project graded on a comparison.

    It shares the recipe's demonstrations, training set, seed, device and precision; only the policy and its
    loop differ (P5's ACT), or, for an ablation, the cameras it may see (P4's front-only ACT: the training set
    without the wrist camera, ADR-067). Its checkpoint is not practice-graded in the notebook: the project's
    exam grades both.

    Attributes:
        policy_id: The policy's id in the project's rubric (`act`); also its folder in the hand-in bundle.
        title: A short human name.
        policy: `lerobot-train` flags that choose and size the policy.
        steps: Optimisation steps.
        batch_size: Samples per step.
        job_name: LeRobot's `--job_name` for its training (`p5_act`).
        dry_run_policy: Download-free replacements of `policy` flags (see `GpuRecipe.dry_run_policy`).
        small_image_policy: Further replacements for the dry run's 64-pixel images.
        rationale: Why these numbers.
        drop_cameras: Cameras removed from the training set before this policy trains (P4: `wrist`).
    """

    policy_id: str
    title: str
    policy: tuple[str, ...]
    steps: int
    batch_size: int
    job_name: str
    dry_run_policy: tuple[str, ...] = ()
    small_image_policy: tuple[str, ...] = ()
    rationale: str = ""
    drop_cameras: tuple[str, ...] = ()


@dataclass(frozen=True)
class GpuRecipe:
    """One GPU reference run for a project.

    Attributes:
        name: The recipe's id (`p4_act_vision`); also the notebook's file name.
        project: The project id the practice rubric names.
        title: A short human name.
        demo: The demonstrations.
        policy: `lerobot-train` flags that choose and size the policy (`--policy.*`, `--dataset.*`).
        dry_run_policy: Flags that replace same-named `policy` flags so that a run needs no downloads (no
            pretrained weights) but keeps the recipe's shapes: the dry run and the memory check use them.
        small_image_policy: Further replacements for the dry run's 64-pixel images (a smaller crop).
        steps: Optimisation steps.
        batch_size: Samples per step, sized for a 16 GB T4 (`baselines/gpu/memory.json`).
        pass_bar: The practice rubric's Pass bar: the Wilson lower bound on `val` (PLAN §5, provisional).
        budget_hours: PLAN §5's compute budget for the whole notebook on one T4.
        extras: LeRobot extras the notebook installs beyond Benchtop Lab's own (`smolvla`).
        rename_map: `(dataset key, policy key)` pairs for a pretrained policy whose cameras have other names
            (LeRobot's `--rename_map`, also given to `benchtop grade`).
        num_workers: Data-loader processes (Kaggle gives 4 CPU cores, a free Colab runtime 2).
        seed: LeRobot's `--seed`.
        rationale: Why these numbers.
        hand_in: The policy id the project's rubric grades this checkpoint as (P4's `act_vision`, P5's
            `diffusion`), or `""`.
            With it the notebook packs the trained checkpoints into a bundle laid out as the project's
            `outputs/` folder expects (`<policy id>/config.json`, ...).
        comparison: A second policy, trained on the same training set (P5's ACT) or on a copy without
            some cameras (P4's `act_front_only`, `drop_cameras`), or `None`.
    """

    name: str
    project: str
    title: str
    demo: DemoSpec
    policy: tuple[str, ...]
    steps: int
    batch_size: int
    pass_bar: float
    budget_hours: float
    dry_run_policy: tuple[str, ...] = ()
    small_image_policy: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()
    rename_map: tuple[tuple[str, str], ...] = ()
    num_workers: int = 4
    seed: int = 1000
    rationale: str = ""
    hand_in: str = ""
    comparison: Comparison | None = None


# P4's ACT flags, shared by `act_vision` and its ablation so the two runs differ only in the data (ADR-067).
_P4_ACT_POLICY: Final[tuple[str, ...]] = (
    "--policy.type=act",
    "--policy.chunk_size=50",
    "--policy.n_action_steps=50",
    "--dataset.image_transforms.enable=true",
)
_P4_ACT_DRY_RUN: Final[tuple[str, ...]] = ("--policy.pretrained_backbone_weights=null",)


RECIPES: Final[dict[str, GpuRecipe]] = {
    "p4_act_vision": GpuRecipe(
        name="p4_act_vision",
        project="p4_seeing_is_believing",
        title="ACT from the front and wrist cameras and the joint state",
        demo=DemoSpec(task="pick_place", episodes=200),
        policy=_P4_ACT_POLICY,
        dry_run_policy=_P4_ACT_DRY_RUN,
        steps=40_000,
        batch_size=32,
        pass_bar=0.60,
        budget_hours=4.0,
        rationale=(
            "LeRobot's ACT (ResNet-18 from ImageNet weights) with 50-step chunks like ACT-state, "
            "and LeRobot's colour and sharpness augmentation for P4's robustness suites; 40k steps × 32 = "
            "1.3M samples, about 25 passes over 200 demonstrations."
        ),
        hand_in="act_vision",
        comparison=Comparison(
            policy_id="act_front_only",
            title="The same ACT recipe without the wrist camera",
            policy=_P4_ACT_POLICY,
            dry_run_policy=_P4_ACT_DRY_RUN,
            steps=40_000,
            batch_size=32,
            job_name="p4_act_front_only",
            drop_cameras=("wrist",),
            rationale=(
                "P4's wrist ablation (chapter 4): the same recipe, seed and training set with the wrist "
                "camera removed, so the exam measures what the wrist camera adds; about 4 more hours on a T4 "
                "(provisional)."
            ),
        ),
    ),
    "p5_diffusion": GpuRecipe(
        name="p5_diffusion",
        project="p5_when_averaging_fails",
        title="Diffusion Policy from the cameras and the joint state",
        demo=DemoSpec(task="obstacle_place", episodes=200),
        policy=(
            "--policy.type=diffusion",
            "--policy.crop_shape=[112,112]",
            "--policy.noise_scheduler_type=DDIM",
            "--policy.num_inference_steps=10",
        ),
        dry_run_policy=("--policy.pretrained_backbone_weights=null",),
        small_image_policy=("--policy.crop_shape=[56,56]",),
        steps=50_000,
        batch_size=64,
        pass_bar=0.60,
        budget_hours=4.0,
        rationale=(
            "LeRobot's Diffusion Policy (ResNet-18 from ImageNet weights, its default; a U-Net denoising "
            "64-step horizons, 32 actions executed per call, LeRobot 0.7's defaults) on both routes around "
            "the obstacle; 112-pixel random crops of 128-pixel images; DDIM with 10 denoising steps so a "
            "graded episode takes seconds, not minutes (P5's inference-speed trade-off)."
        ),
        hand_in="diffusion",
        comparison=Comparison(
            policy_id="act",
            title="ACT from the same cameras, joint state and training set",
            policy=(
                "--policy.type=act",
                "--policy.chunk_size=50",
                "--policy.n_action_steps=50",
                "--dataset.image_transforms.enable=true",
            ),
            dry_run_policy=("--policy.pretrained_backbone_weights=null",),
            steps=40_000,
            batch_size=32,
            job_name="p5_act",
            rationale=(
                "P4's recipe for ACT from two cameras (50-action chunks, ResNet-18 from ImageNet weights, "
                "LeRobot's colour and sharpness augmentation; about 4 more hours on a T4, provisional) on "
                "P5's training set. Each policy keeps its own recipe, as a practitioner would use it; the "
                "two share the data, the cameras, the training seed and the exam (ADR-056, ADR-064)."
            ),
        ),
    ),
    "p6_smolvla": GpuRecipe(
        name="p6_smolvla",
        project="p6_language_in_the_loop",
        title="SmolVLA fine-tuned on language-conditioned sorting",
        demo=DemoSpec(task="sort", episodes=200, policy_inputs=("state", "front", "wrist", "language")),
        policy=(
            "--policy.path=lerobot/smolvla_base",
            "--policy.load_vlm_weights=false",
            "--policy.empty_cameras=1",
        ),
        dry_run_policy=("--policy.path=", "--policy.type=smolvla"),
        rename_map=(
            ("observation.images.front", "observation.images.camera1"),
            ("observation.images.wrist", "observation.images.camera2"),
        ),
        steps=10_000,
        batch_size=32,
        pass_bar=0.50,
        budget_hours=6.0,
        extras=("smolvla",),
        rationale=(
            "LeRobot's SmolVLA (450M parameters) from `lerobot/smolvla_base`, training the action expert "
            "only (LeRobot's default; the vision encoder and language model stay frozen) in fp32 weights "
            "with fp16 "
            "autocast, because the T4 has no bfloat16; 10k steps × 32 = 320k samples fits P6's 6-hour budget."
        ),
    ),
}


def get_recipe(name: str) -> GpuRecipe:
    """The recipe called `name`.

    Raises:
        BenchtopError: If there is no such recipe.
    """
    try:
        return RECIPES[name]
    except KeyError:
        raise BenchtopError(
            f"There is no GPU recipe called {name!r}.",
            cause=f"The recipes are {', '.join(sorted(RECIPES))}.",
            fix="Set RECIPE in the notebook's first code cell to one of them.",
        ) from None
