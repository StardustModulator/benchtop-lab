# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The commands of P3's scaling experiment: chapter 7's `benchtop demo`, `lerobot-train` and practice grade.

`Recipe` is chapter 2's training recipe, `plan_for` the paths one size uses (`outputs/scaling/{demos,mlp,
grade}-N`), and each `*_command` the command line for one size, as it runs and as it is shown (`uv run …`).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "POLICY",
    "POLICY_TYPE",
    "PRACTICE_EPISODES",
    "PRACTICE_SUITE",
    "SCALING_DIR",
    "Command",
    "Recipe",
    "Runner",
    "SizePlan",
    "demo_command",
    "grade_command",
    "plan_for",
    "subprocess_runner",
    "train_command",
]

POLICY: Final = "mlp"
POLICY_TYPE: Final = "benchtop_mlp"
"""The LeRobot policy type of chapter 2's recipe."""
PRACTICE_EPISODES: Final = 30
"""Episodes of the rubric's `practice` suite."""
PRACTICE_SUITE: Final = "practice"
SCALING_DIR: Final = "outputs/scaling"


@dataclass(frozen=True)
class Recipe:
    """The chapter 2 training recipe, and how the demonstrations are recorded. Only the size changes."""

    steps: int = 20_000
    batch_size: int = 256
    noise: float = 1.0
    max_attempts: int = 1000
    hidden_dims: str = "[256,256,256]"
    chunk_size: int = 30
    learning_rate: float = 0.001
    num_workers: int = 2
    threads: int = 2
    grade_workers: int | None = None
    """Worker processes for each practice grade; `None` lets the grader choose (processors minus one)."""


@dataclass(frozen=True)
class SizePlan:
    """Where one size's dataset, training run and grade live, relative to the project folder."""

    demonstrations: int
    dataset: str
    repo_id: str
    train_dir: str
    checkpoint: str
    grade_dir: str
    trained_here: bool = True
    """False for the baseline: chapter 2 trained it, so the experiment only grades it."""

    @property
    def results(self) -> str:
        """The grade's `results.json`."""
        return f"{self.grade_dir}/results.json"


@dataclass(frozen=True)
class Command:
    """A command to run in the project folder, and how to show it."""

    argv: tuple[str, ...]
    env: Mapping[str, str]
    shown: str


Runner = Callable[[Command, Path], int]
"""`(command, project folder) → exit status`."""


def plan_for(demonstrations: int) -> SizePlan:
    """The paths chapter 7 uses for one size: `outputs/scaling/{demos,mlp,grade}-N`."""
    n = demonstrations
    return SizePlan(
        demonstrations=n,
        dataset=f"{SCALING_DIR}/demos-{n}",
        repo_id=f"local/pick_place-noise-{n}",
        train_dir=f"{SCALING_DIR}/mlp-{n}",
        checkpoint=f"{SCALING_DIR}/mlp-{n}/checkpoints/last/pretrained_model",
        grade_dir=f"{SCALING_DIR}/grade-{n}",
    )


def _command(tool: str, args: Sequence[str], env: Mapping[str, str] | None = None) -> Command:
    env = dict(env or {})
    prefix = "".join(f"{key}={value} " for key, value in env.items())
    shown = prefix + "uv run " + shlex.join([tool, *args])
    return Command(argv=(_executable(tool), *args), env=env, shown=shown)


def _executable(tool: str) -> str:
    """The tool from this Python's environment (the one `uv run` would use), else from `PATH`."""
    beside = Path(sys.executable).with_name(tool)
    if beside.exists():
        return str(beside)
    return shutil.which(tool) or tool


def demo_command(plan: SizePlan, recipe: Recipe) -> Command:
    """Chapter 7's `benchtop demo` line for one size (chapter 1's settings, fewer episodes)."""
    return _command(
        "benchtop",
        [
            "demo",
            "pick_place",
            "--cameras",
            "none",
            "--episodes",
            str(plan.demonstrations),
            "--noise",
            str(recipe.noise),
            "--max-attempts",
            str(recipe.max_attempts),
            "--out",
            plan.dataset,
            "--repo-id",
            plan.repo_id,
        ],
    )


def train_command(plan: SizePlan, recipe: Recipe) -> Command:
    """Chapter 7's `lerobot-train` line for one size (chapter 2's recipe on that size's dataset)."""
    name = Path(plan.train_dir).name
    return _command(
        "lerobot-train",
        [
            f"--policy.type={POLICY_TYPE}",
            "--policy.discover_packages_path=benchtop_core.policies.mlp",
            f"--policy.hidden_dims={recipe.hidden_dims}",
            f"--policy.chunk_size={recipe.chunk_size}",
            f"--policy.n_action_steps={recipe.chunk_size}",
            f"--policy.optimizer_lr={recipe.learning_rate}",
            "--policy.device=cpu",
            "--policy.push_to_hub=false",
            f"--dataset.repo_id={plan.repo_id}",
            f"--dataset.root={plan.dataset}",
            f"--steps={recipe.steps}",
            f"--batch_size={recipe.batch_size}",
            f"--num_workers={recipe.num_workers}",
            f"--save_freq={recipe.steps}",
            f"--log_freq={max(1, min(1000, recipe.steps // 20))}",
            "--trackio.enable=false",
            f"--output_dir={plan.train_dir}",
            f"--job_name={name}",
        ],
        {"OMP_NUM_THREADS": str(recipe.threads)},
    )


def grade_command(plan: SizePlan, recipe: Recipe | None = None) -> Command:
    """Chapter 7's practice grade for one size: the `practice` suite, no videos, its own run folder."""
    workers = (recipe or Recipe()).grade_workers
    return _command(
        "benchtop",
        [
            "grade",
            ".",
            "--policy",
            f"{POLICY}={plan.checkpoint}",
            "--suites",
            PRACTICE_SUITE,
            "--no-videos",
            "--out",
            plan.grade_dir,
            *([] if workers is None else ["--workers", str(workers)]),
        ],
    )


def subprocess_runner(command: Command, project: Path) -> int:
    """Run a command in the project folder with the terminal attached, and return its exit status."""
    env = {**os.environ, **command.env}
    return subprocess.run(command.argv, cwd=project, env=env, check=False).returncode
