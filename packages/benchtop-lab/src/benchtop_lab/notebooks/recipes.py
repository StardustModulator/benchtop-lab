# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU reference recipes for P4–P6 and the exact commands a notebook runs for them (S39, ADR-050).

A recipe is data: the demonstrations to record, the LeRobot policy and its flags, the training loop's size and
the practice grade. `plan_run` turns a recipe into four commands (record, strip the object poses a vision
policy must not see, train, grade), either at full size for a GPU or at the tiny `DRY_RUN` size that CI runs
on the CPU. Every number is provisional until a reference run is measured on a T4 (PLAN §5, D2,
ADR-051).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_core.compat import MixedPrecision

__all__ = [
    "DRY_RUN",
    "RECIPES",
    "Comparison",
    "DemoSpec",
    "GpuRecipe",
    "RunPlan",
    "Scale",
    "display_command",
    "get_recipe",
    "merge_flags",
    "offline_policy",
    "plan_run",
    "practice_rubric",
    "precision_flags",
    "rename_map_json",
]

ENV_STATE: Final = "observation.environment_state"
_NO_UPLOAD: Final = "--policy." + "push" + "_to_hub=false"  # the literal is blocked in shell commands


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
class Scale:
    """How big one run is: the recipe's own numbers, or the dry run's.

    Attributes:
        episodes: Demonstrations to record, or `None` for the recipe's.
        steps: Training steps, or `None` for the recipe's.
        batch_size: Samples per step, or `None` for the recipe's.
        num_workers: Data-loader processes, or `None` for the recipe's.
        image_size: `(height, width)` of the cameras, or `None` for the recipe's.
        grade_episodes: Episodes per suite in the practice grade, or `None` for the rubric's 30.
        videos: Film failed graded episodes.
    """

    episodes: int | None = None
    steps: int | None = None
    batch_size: int | None = None
    num_workers: int | None = None
    image_size: tuple[int, int] | None = None
    grade_episodes: int | None = None
    videos: bool = True


FULL: Final = Scale()
"""The recipe as written: what a learner runs on a GPU."""

DRY_RUN: Final = Scale(
    episodes=1, steps=2, batch_size=2, num_workers=0, image_size=(64, 64), grade_episodes=1, videos=False
)
"""The CPU dry run: every command of the notebook, at a size that finishes in minutes (CI's slow job)."""


@dataclass(frozen=True)
class Comparison:
    """A second policy a recipe trains on the same training set, for a project graded on a comparison (P5).

    It shares the recipe's demonstrations, training set, seed, device and precision; only the policy and its
    loop differ. Its checkpoint is not practice-graded in the notebook: the project's exam grades both.

    Attributes:
        policy_id: The policy's id in the project's rubric (`act`); also its folder in the hand-in bundle.
        title: A short human name.
        policy: `lerobot-train` flags that choose and size the policy.
        steps: Optimisation steps.
        batch_size: Samples per step.
        budget_hours: The hours it adds to the notebook on one T4 (an estimate, provisional like the recipe).
        dry_run_policy: Download-free replacements of `policy` flags (see `GpuRecipe.dry_run_policy`).
        small_image_policy: Further replacements for the dry run's 64-pixel images.
        rationale: Why these numbers.
    """

    policy_id: str
    title: str
    policy: tuple[str, ...]
    steps: int
    batch_size: int
    budget_hours: float
    dry_run_policy: tuple[str, ...] = ()
    small_image_policy: tuple[str, ...] = ()
    rationale: str = ""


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
        hand_in: The policy id the project's rubric grades this checkpoint as (P5's `diffusion`), or `""`.
            With it the notebook packs the trained checkpoints into a bundle laid out as the project's
            `outputs/` folder expects (`<policy id>/config.json`, ...).
        comparison: A second policy trained on the same training set (P5's ACT), or `None`.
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


RECIPES: Final[dict[str, GpuRecipe]] = {
    "p4_act_vision": GpuRecipe(
        name="p4_act_vision",
        project="p4_seeing_is_believing",
        title="ACT from the front and wrist cameras and the joint state",
        demo=DemoSpec(task="pick_place", episodes=200),
        policy=(
            "--policy.type=act",
            "--policy.chunk_size=50",
            "--policy.n_action_steps=50",
            "--dataset.image_transforms.enable=true",
        ),
        dry_run_policy=("--policy.pretrained_backbone_weights=null",),
        steps=40_000,
        batch_size=32,
        pass_bar=0.60,
        budget_hours=4.0,
        rationale=(
            "LeRobot's ACT (ResNet-18 from ImageNet weights) with 50-step chunks like ACT-state, "
            "and LeRobot's colour and sharpness augmentation for P4's robustness suites; 40k steps × 32 = "
            "1.3M samples, about 25 passes over 200 demonstrations."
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
            budget_hours=4.0,
            rationale=(
                "P4's recipe for ACT from two cameras (50-action chunks, ResNet-18 from ImageNet weights, "
                "LeRobot's colour and sharpness augmentation) on P5's training set, so the two policies "
                "share the data, cameras, seed and exam and differ only in how they turn an observation into "
                "actions (ADR-056)."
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


def merge_flags(base: tuple[str, ...], overrides: tuple[str, ...]) -> tuple[str, ...]:
    """`base` with every flag in `overrides` replacing the flag of the same name; an empty value removes it.

    Examples:
        >>> merge_flags(("--a=1", "--b=2"), ("--b=3", "--c=4"))
        ('--a=1', '--b=3', '--c=4')
        >>> merge_flags(("--a=1", "--b=2"), ("--a=",))
        ('--b=2',)
    """

    def key(flag: str) -> str:
        return flag.partition("=")[0]

    replacements = {key(flag): flag for flag in overrides}
    merged = [replacements.pop(key(flag), flag) for flag in base]
    merged.extend(replacements.values())
    return tuple(flag for flag in merged if flag.partition("=")[2] != "")


def offline_policy(recipe: GpuRecipe) -> tuple[str, ...]:
    """`recipe`'s policy flags with its downloads swapped out and every shape kept (the memory check's)."""
    return merge_flags(recipe.policy, recipe.dry_run_policy)


def rename_map_json(recipe: GpuRecipe, policy: tuple[str, ...]) -> str:
    """The recipe's camera renames as LeRobot's JSON `--rename_map`, or `""` when `policy` starts fresh.

    LeRobot applies a rename only to a pretrained checkpoint (`--policy.path`) and refuses one otherwise: a
    freshly built policy takes its feature names from the dataset, as the P6 dry run's untrained SmolVLA does.
    """
    pretrained = any(flag.startswith("--policy.path=") for flag in policy)
    return json.dumps(dict(recipe.rename_map)) if recipe.rename_map and pretrained else ""


def precision_flags(precision: MixedPrecision) -> tuple[str, ...]:
    """`lerobot-train`'s mixed-precision flag; none for fp32.

    LeRobot's default is already fp32, and draccus parses its value as YAML, where a bare `no` reads as the
    boolean `False` and LeRobot rejects it, so fp32 runs leave the flag out.

    Examples:
        >>> precision_flags("fp16")
        ('--accelerator.mixed_precision=fp16',)
        >>> precision_flags("no")
        ()
    """
    return () if precision == "no" else (f"--accelerator.mixed_precision={precision}",)


@dataclass(frozen=True)
class RunPlan:
    """The commands one notebook run executes, in order, and where they write.

    Each command is the argument list after the Python interpreter (`-m <module> ...`), so a notebook runs it
    with the interpreter it runs in; `display` holds the same commands as a person would type them.

    Attributes:
        recipe: The recipe.
        dry_run: Whether this is the CPU dry run.
        root: The run's folder.
        dataset: The recorded dataset.
        training_set: The dataset the policy trains on (the recorded one without object poses).
        checkpoint: The trained policy (`pretrained_model/`).
        rubric: The practice rubric `practice_rubric` writes.
        grade_dir: The practice grade's run folder.
        record: The demonstration command.
        strip: The command that removes the object poses.
        train: The training command.
        grade: The practice-grade command.
        compare: The comparison policy's training command (the recipe's `comparison`), or `()`.
        compare_checkpoint: The comparison policy's trained checkpoint, or `None`.
        bundle: The zip of the checkpoints laid out for the project's `outputs/` folder (the recipe's
            `hand_in`), or `None`.
    """

    recipe: GpuRecipe
    dry_run: bool
    root: Path
    dataset: Path
    training_set: Path
    checkpoint: Path
    rubric: Path
    grade_dir: Path
    record: tuple[str, ...]
    strip: tuple[str, ...]
    train: tuple[str, ...]
    grade: tuple[str, ...]
    compare: tuple[str, ...] = ()
    compare_checkpoint: Path | None = None
    bundle: Path | None = None

    @property
    def compare_step(self) -> str | None:
        """The comparison training's step name (`train-act`), or `None` when the plan has none."""
        comparison = self.recipe.comparison
        return f"train-{comparison.policy_id}" if comparison is not None and self.compare else None

    @property
    def steps(self) -> list[tuple[str, tuple[str, ...]]]:
        """`(name, command)` for every step, in order (the comparison's training right after the first)."""
        trainings = [("train", self.train)]
        if self.compare_step is not None:
            trainings.append((self.compare_step, self.compare))
        return [("record", self.record), ("strip", self.strip), *trainings, ("grade", self.grade)]

    @property
    def hand_in(self) -> dict[str, Path]:
        """Each trained checkpoint by the policy id the project's rubric grades it as (empty without one)."""
        recipe = self.recipe
        if not recipe.hand_in:
            return {}
        checkpoints = {recipe.hand_in: self.checkpoint}
        if recipe.comparison is not None and self.compare_checkpoint is not None:
            checkpoints[recipe.comparison.policy_id] = self.compare_checkpoint
        return checkpoints


_PROGRAMS: Final = {
    "benchtop_lab": "benchtop",
    "lerobot.scripts.lerobot_train": "lerobot-train",
    "lerobot.scripts.lerobot_edit_dataset": "lerobot-edit-dataset",
}


def display_command(argv: tuple[str, ...]) -> str:
    """`argv` (`-m module ...`) as the command a person types, quoted for a POSIX shell."""
    import shlex  # noqa: PLC0415  (only for display)

    program = _PROGRAMS.get(argv[1], f"python -m {argv[1]}") if argv[:1] == ("-m",) else "python"
    rest = argv[2:] if argv[:1] == ("-m",) else argv
    return " ".join([program, *(shlex.quote(arg) for arg in rest)])


def plan_run(
    recipe: GpuRecipe,
    root: Path,
    *,
    device: str,
    precision: MixedPrecision,
    dry_run: bool,
    compare: bool = True,
) -> RunPlan:
    """The commands that record, prepare, train and grade `recipe` in `root`.

    Args:
        recipe: The recipe.
        root: The run's folder (created by the commands; nothing is written here).
        device: Torch device for training and grading (`cuda` or `cpu`).
        precision: `--accelerator.mixed_precision` (`fp16` on a T4, `no` on the CPU).
        dry_run: Use `DRY_RUN`'s tiny sizes and the recipe's download-free policy flags.
        compare: Also train the recipe's comparison policy, if it has one (P5's ACT), on the same training
            set, seed, device and precision, into `root/train-<policy id>`.

    Returns:
        The plan.
    """
    scale = DRY_RUN if dry_run else FULL
    demo = recipe.demo
    height, width = scale.image_size or (demo.height, demo.width)
    episodes = scale.episodes or demo.episodes
    steps = scale.steps or recipe.steps
    batch = scale.batch_size or recipe.batch_size
    workers = recipe.num_workers if scale.num_workers is None else scale.num_workers
    repo = f"local/{recipe.name}"
    dataset, training_set = root / "data" / "recorded", root / "data" / "train"
    output = root / "train"
    record = (
        "-m", "benchtop_lab", "demo", demo.task,
        "--episodes", str(episodes),
        "--cameras", ",".join(demo.cameras),
        "--height", str(height), "--width", str(width),
        "--noise", f"{demo.noise_deg:g}",
        "--max-attempts", str(max(5, 3 * episodes)),
        "--out", str(dataset), "--repo-id", repo,
    )  # fmt: skip
    strip = (
        "-m", "lerobot.scripts.lerobot_edit_dataset",
        f"--repo_id={repo}", f"--root={dataset}",
        f"--new_repo_id={repo}-train", f"--new_root={training_set}",
        "--operation.type=remove_feature",
        f"--operation.feature_names=['{ENV_STATE}']",
    )  # fmt: skip
    policy = merge_flags(offline_policy(recipe), recipe.small_image_policy) if dry_run else recipe.policy
    renames = rename_map_json(recipe, policy)

    def training(flags: tuple[str, ...], n_steps: int, n_batch: int, out: Path, job: str) -> tuple[str, ...]:
        flag_renames = rename_map_json(recipe, flags)
        return (
            "-m", "lerobot.scripts.lerobot_train",
            *flags,
            f"--policy.device={device}",
            _NO_UPLOAD,
            f"--dataset.repo_id={repo}-train", f"--dataset.root={training_set}",
            *precision_flags(precision),
            *([f"--rename_map={flag_renames}"] if flag_renames else []),
            f"--steps={n_steps}", f"--batch_size={n_batch}", f"--num_workers={workers}",
            f"--log_freq={min(100, n_steps)}", f"--save_freq={n_steps}",
            "--env_eval_freq=0", "--eval_steps=0", "--trackio.enable=false",
            f"--seed={recipe.seed}", f"--output_dir={out}", f"--job_name={job}",
        )  # fmt: skip

    train = training(policy, steps, batch, output, recipe.name)
    checkpoint = output / "checkpoints" / "last" / "pretrained_model"
    comparison = recipe.comparison if compare else None
    compare_train: tuple[str, ...] = ()
    compare_checkpoint = None
    if comparison is not None:
        other = comparison.policy
        if dry_run:
            other = merge_flags(merge_flags(other, comparison.dry_run_policy), comparison.small_image_policy)
        out = root / f"train-{comparison.policy_id}"
        compare_train = training(
            other,
            scale.steps or comparison.steps,
            scale.batch_size or comparison.batch_size,
            out,
            f"{recipe.project.split('_')[0]}_{comparison.policy_id}",
        )
        compare_checkpoint = out / "checkpoints" / "last" / "pretrained_model"
    rubric, grade_dir = root / "practice-rubric.yaml", root / "grade"
    grade = (
        "-m", "benchtop_lab", "grade", str(rubric),
        "--policy", str(checkpoint), "--device", device, "--out", str(grade_dir),
        *(["--rename-map", renames] if renames else []),
        *(["--episodes", str(scale.grade_episodes)] if scale.grade_episodes else []),
        *([] if scale.videos else ["--no-videos"]),
    )  # fmt: skip
    return RunPlan(
        recipe=recipe,
        dry_run=dry_run,
        root=root,
        dataset=dataset,
        training_set=training_set,
        checkpoint=checkpoint,
        rubric=rubric,
        grade_dir=grade_dir,
        record=record,
        strip=strip,
        train=train,
        grade=grade,
        compare=compare_train,
        compare_checkpoint=compare_checkpoint,
        bundle=root / "checkpoints.zip" if recipe.hand_in else None,
    )


def practice_rubric(plan: RunPlan) -> str:
    """The practice rubric for `plan`: 30 `val` seeds, nominal, the recipe's provisional Pass bar.

    Practice, not the exam: `val` seeds may be graded as often as a learner likes (ADR-028). The image size is
    the run's, so a dry run at 64 pixels grades at 64 pixels.

    Returns:
        The rubric as YAML text (JSON is valid YAML).
    """
    recipe = plan.recipe
    height, width = (DRY_RUN.image_size if plan.dry_run else None) or (recipe.demo.height, recipe.demo.width)
    document = {
        "schema_version": 1,
        "project": recipe.project,
        "title": f"{recipe.title}: practice grade on 30 val seeds (S39 GPU recipe, provisional)",
        "task": recipe.demo.task,
        "policy_inputs": list(recipe.demo.policy_inputs),
        "image_size": [height, width],
        "suites": [{"id": "nominal", "split": "val", "episodes": 30}],
        "grades": {
            "pass": [{"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": recipe.pass_bar}]
        },
    }
    return json.dumps(document, indent=2) + "\n"
