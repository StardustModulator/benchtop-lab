# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Run P3's scaling experiment: record, train and practice-grade the chapter 2 MLP recipe at several sizes.

Each size runs the three commands chapter 7 shows (`benchtop demo`, `lerobot-train`, `benchtop grade
--suites practice`), printed before they run, with the size in every path. A size whose prediction is missing
from `reflections.md` is refused before anything runs, and the prediction is read again just before its grade
starts and stored with the time. Finished work is reused: a complete dataset or checkpoint is not rebuilt,
and a size already in `outputs/scaling.json` is not graded again, so an interrupted run continues where it
stopped. After every size the record and the plot are rewritten.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_results, write_text_atomic
from benchtop_lab.scaling.plot import scaling_svg
from benchtop_lab.scaling.record import (
    PREDICTION_SECTION,
    RECORD,
    ScalingRecord,
    ScalingRun,
    parse_predictions,
    read_record,
    utc_now,
    write_record,
)

if TYPE_CHECKING:
    from datetime import datetime

    from benchtop_grade.models import Results, SuiteResult

__all__ = [
    "BASELINE",
    "DEFAULT_SIZES",
    "PLOT",
    "POLICY",
    "PRACTICE_EPISODES",
    "PRACTICE_SUITE",
    "CheckpointFacts",
    "Command",
    "Recipe",
    "Runner",
    "SizePlan",
    "checkpoint_facts",
    "dataset_size",
    "demo_command",
    "grade_command",
    "inside",
    "measured_run",
    "plan_for",
    "practice_grade",
    "run_experiment",
    "same_checkpoint",
    "subprocess_runner",
    "train_command",
]

DEFAULT_SIZES: Final = (25, 50, 100)
BASELINE: Final = "outputs/train/mlp/checkpoints/last/pretrained_model"
"""Chapter 2's MLP (trained on chapter 1's 400 demonstrations): the experiment's largest point."""
PLOT: Final = "outputs/scaling.svg"
POLICY: Final = "mlp"
PRACTICE_EPISODES: Final = 30
"""Episodes of the rubric's `practice` suite."""
PRACTICE_SUITE: Final = "practice"
SCALING_DIR: Final = "outputs/scaling"
_TRAIN_FINISHED: Final = "model.safetensors"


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
            "--policy.type=benchtop_mlp",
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


def _read_json(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        msg = f"{path} cannot be read as JSON ({error})"
        raise ValueError(msg) from error
    if not isinstance(data, dict):
        msg = f"{path} does not hold a JSON object"
        raise ValueError(msg)
    return data


def dataset_size(folder: Path) -> tuple[int, int] | None:
    """`(episodes, frames)` from a LeRobot dataset's `meta/info.json`, or `None` when it has none."""
    info = folder / "meta" / "info.json"
    if not info.is_file():
        return None
    data = _read_json(info)
    episodes, frames = data.get("total_episodes"), data.get("total_frames")
    if not isinstance(episodes, int) or not isinstance(frames, int):
        msg = f"{info} has no whole total_episodes and total_frames"
        raise ValueError(msg)
    return episodes, frames


@dataclass(frozen=True)
class CheckpointFacts:
    """What a checkpoint's `train_config.json` says about its training."""

    dataset: str
    steps: int
    batch_size: int


def checkpoint_facts(checkpoint: Path) -> CheckpointFacts:
    """Read the dataset folder, steps and batch size a `pretrained_model` was trained with.

    Raises:
        ValueError: If `train_config.json` is missing or lacks those fields.
    """
    data = _read_json(checkpoint / "train_config.json")
    dataset = data.get("dataset")
    root = dataset.get("root") if isinstance(dataset, dict) else None
    steps, batch = data.get("steps"), data.get("batch_size")
    if not isinstance(root, str) or not isinstance(steps, int) or not isinstance(batch, int):
        msg = f"{checkpoint / 'train_config.json'} has no dataset.root, steps and batch_size"
        raise ValueError(msg)
    return CheckpointFacts(dataset=root, steps=steps, batch_size=batch)


def same_checkpoint(base: Path, ref: str, checkpoint: str) -> bool:
    """Whether a grade's policy `ref` names the checkpoint folder `checkpoint`, both relative to `base`.

    The grader records refs with symbolic links resolved (`checkpoints/last` becomes `checkpoints/020000`),
    so the two are compared as resolved paths.
    """
    try:
        return (base / ref).resolve() == (base / checkpoint).resolve()
    except (OSError, RuntimeError):
        return False


def practice_grade(results: Results, base: Path, checkpoint: str) -> SuiteResult | None:
    """The practice suite of the LeRobot checkpoint `checkpoint` in a grade's results, or `None`."""
    return next(
        (
            suite
            for policy in results.policies
            if policy.kind == "lerobot_checkpoint" and same_checkpoint(base, policy.ref, checkpoint)
            for suite in policy.suites
            if suite.suite_id == PRACTICE_SUITE
        ),
        None,
    )


def measured_run(
    project: Path, plan: SizePlan, prediction: int | None, predicted_at: datetime | None
) -> ScalingRun:
    """Build a size's record entry from its files: the checkpoint's config, its dataset and its grade.

    Raises:
        BenchtopError: If the grade did not grade this checkpoint on the practice suite.
        ValueError: If the checkpoint or its dataset cannot be read.
    """
    facts = checkpoint_facts(project / plan.checkpoint)
    size = dataset_size(project / facts.dataset)
    if size is None:
        msg = f"the dataset {facts.dataset} that {plan.checkpoint} was trained on has no meta/info.json"
        raise ValueError(msg)
    results = load_results(project / plan.results)
    suite = practice_grade(results, project, plan.checkpoint)
    if suite is None:
        raise BenchtopError(
            f"{plan.results} has no practice grade of {plan.checkpoint}.",
            cause="The grade was run for another checkpoint or suite, or stopped early.",
            fix=f"Delete {plan.grade_dir} and run the scaling script again.",
        )
    return ScalingRun(
        demonstrations=size[0],
        prediction=prediction,
        predicted_at_utc=predicted_at,
        dataset=facts.dataset,
        checkpoint=plan.checkpoint,
        results=plan.results,
        steps=facts.steps,
        batch_size=facts.batch_size,
        frames=size[1],
        successes=suite.successes,
        episodes=suite.n,
        rate=suite.rate,
        low=suite.lb95,
        high=suite.ub95,
        graded_at_utc=results.created_at_utc,
    )


def _missing_prediction(size: int) -> BenchtopError:
    return BenchtopError(
        f"reflections.md has no prediction for {size} demonstrations.",
        cause=f"Every size needs its prediction in the {PREDICTION_SECTION} section before it runs.",
        fix=(
            f"Add the line `- {size} demonstrations: <successes> of {PRACTICE_EPISODES}` under "
            f"`## {PREDICTION_SECTION}` in reflections.md, then run the script again."
        ),
    )


def _predictions(project: Path) -> dict[int, int]:
    path = project / "reflections.md"
    if not path.is_file():
        raise BenchtopError(
            f"There is no reflections.md in {project}.",
            cause="The predictions are written before the experiment runs (chapter 7).",
            fix="Copy starter/reflections.md to the project folder and write your scaling_prediction first.",
        )
    return parse_predictions(path.read_text(encoding="utf-8"), episodes=PRACTICE_EPISODES)


def _run(command: Command, project: Path, runner: Runner, say: Callable[[str], None]) -> None:
    say(f"$ {command.shown}")
    status = runner(command, project)
    if status != 0:
        raise BenchtopError(
            f"`{command.shown}` failed with exit status {status}.",
            cause="Its own message above says why (a missing dataset, a full disk, an interrupted run).",
            fix="Fix that, then run the scaling script again: finished sizes are kept.",
        )


def _ensure_dataset(
    project: Path, plan: SizePlan, recipe: Recipe, runner: Runner, say: Callable[[str], None]
) -> None:
    folder = project / plan.dataset
    try:
        size = dataset_size(folder)
    except ValueError:
        size = None
    if size is not None and size[0] == plan.demonstrations:
        say(f"Reusing {plan.dataset} ({size[0]} demonstrations).")
        return
    if folder.exists():
        raise BenchtopError(
            f"{plan.dataset} exists but is not a dataset of {plan.demonstrations} demonstrations.",
            cause="An earlier recording was interrupted or used another size.",
            fix=f"Delete it (rm -rf {plan.dataset}) and run the scaling script again.",
        )
    _run(demo_command(plan, recipe), project, runner, say)


def _ensure_checkpoint(
    project: Path, plan: SizePlan, recipe: Recipe, runner: Runner, say: Callable[[str], None]
) -> None:
    if (project / plan.checkpoint / _TRAIN_FINISHED).is_file():
        say(f"Reusing {plan.checkpoint}.")
        return
    if (project / plan.train_dir).exists():
        raise BenchtopError(
            f"{plan.train_dir} exists but holds no finished checkpoint.",
            cause="An earlier training run was interrupted (lerobot-train will not reuse a folder).",
            fix=f"Delete it (rm -rf {plan.train_dir}) and run the scaling script again.",
        )
    _run(train_command(plan, recipe), project, runner, say)


def inside(base: Path, relative: str) -> Path | None:
    """`base / relative`, or `None` when it resolves outside `base` (an absolute path or `..`)."""
    path = base / relative
    try:
        path.resolve().relative_to(base.resolve())
    except (OSError, RuntimeError, ValueError):
        return None
    return path


def _baseline_plan(project: Path, baseline: str, say: Callable[[str], None]) -> SizePlan | None:
    checkpoint = project / baseline
    if not (checkpoint / _TRAIN_FINISHED).is_file():
        say(f"No finished checkpoint at {baseline} (chapter 2 trains it), so it adds no point.")
        return None
    try:
        facts = checkpoint_facts(checkpoint)
        folder = inside(project, facts.dataset)
        size = dataset_size(folder) if folder is not None else None
    except ValueError as error:
        say(f"{baseline} adds no point: {error}.")
        return None
    if size is None:
        say(
            f"{baseline} adds no point: the dataset it was trained on ({facts.dataset}) is not a dataset "
            "inside this folder."
        )
        return None
    return SizePlan(
        demonstrations=size[0],
        dataset=facts.dataset,
        repo_id="",
        train_dir=str(Path(baseline).parents[2]),
        checkpoint=baseline,
        grade_dir=f"{SCALING_DIR}/grade-{size[0]}",
        trained_here=False,
    )


def _dry_runner(command: Command, project: Path) -> int:
    return 0


def _plans(
    project: Path, ordered: list[int], baseline: str | None, say: Callable[[str], None]
) -> list[SizePlan]:
    plans = [plan_for(size) for size in ordered]
    extra = _baseline_plan(project, baseline, say) if baseline else None
    if extra is not None and extra.demonstrations not in ordered:
        plans.append(extra)
    return plans


def _prediction_now(project: Path, plan: SizePlan, clock: Callable[[], datetime]) -> tuple[int, datetime]:
    current = _predictions(project)
    if plan.demonstrations not in current:
        raise _missing_prediction(plan.demonstrations)
    return current[plan.demonstrations], clock()


def run_experiment(
    project: Path,
    sizes: Sequence[int] = DEFAULT_SIZES,
    *,
    recipe: Recipe | None = None,
    baseline: str | None = BASELINE,
    runner: Runner = subprocess_runner,
    say: Callable[[str], None] = print,
    clock: Callable[[], datetime] = utc_now,
    dry_run: bool = False,
) -> ScalingRecord:
    """Run the experiment for every size and write `outputs/scaling.json` and `outputs/scaling.svg`.

    Args:
        project: The project folder (holds `rubric.yaml` and `reflections.md`).
        sizes: Dataset sizes to record, train and grade, each predicted in `reflections.md`.
        recipe: The training recipe; chapter 2's by default.
        baseline: A finished checkpoint (chapter 2's) to practice-grade as one more, unpredicted, point;
            `None`, a missing checkpoint or one trained on a dataset outside `project` adds nothing.
        runner: Runs one command; the default runs it as a subprocess.
        say: Prints one line of progress.
        clock: The time a prediction is read (tests pass a fixed clock).
        dry_run: Check the predictions and print the commands that would run, but run and write nothing.

    Returns:
        The record as written (with `dry_run`, the record as it already was).

    Raises:
        BenchtopError: If a size has no prediction, a command fails, or a folder is in the way.
    """
    recipe = recipe or Recipe()
    ordered = sorted(set(sizes))
    if not ordered or ordered[0] < 1:
        raise BenchtopError(
            f"The sizes {list(sizes)} are not a list of positive numbers of demonstrations.",
            cause="The --sizes option was empty or held zero.",
            fix="Run the script with --sizes 25 50 100.",
        )
    predictions = _predictions(project)
    missing = [size for size in ordered if size not in predictions]
    if missing:
        raise _missing_prediction(missing[0])
    record_path = project / RECORD
    record = read_record(record_path) or ScalingRecord()
    run_command = _dry_runner if dry_run else runner
    for plan in _plans(project, ordered, baseline, say):
        say(f"\n{plan.demonstrations:,} demonstrations")
        done = record.run_for(plan.demonstrations)
        if done is not None and done.checkpoint == plan.checkpoint and (project / done.results).is_file():
            say(f"Already graded: {done.successes} of {done.episodes} (kept, with its prediction).")
            continue
        prediction: int | None = None
        predicted_at: datetime | None = None
        if plan.trained_here:
            _ensure_dataset(project, plan, recipe, run_command, say)
            _ensure_checkpoint(project, plan, recipe, run_command, say)
            prediction, predicted_at = _prediction_now(project, plan, clock)
            say(f"Prediction read from reflections.md: {prediction} of {PRACTICE_EPISODES}.")
        _run(grade_command(plan, recipe), project, run_command, say)
        if dry_run:
            continue
        try:
            run = measured_run(project, plan, prediction, predicted_at)
        except ValueError as error:
            raise BenchtopError(
                f"Could not read what {plan.demonstrations} demonstrations produced: {error}.",
                cause="A file of the dataset, the checkpoint or the grade is missing or damaged.",
                fix="Check the folder named above, delete it if it is broken, and run the script again.",
            ) from error
        record = record.with_run(run)
        write_record(record, record_path)
        _write_plot(record, project / PLOT)
        say(f"Graded: {run.successes} of {run.episodes}, 95% interval [{run.low:.2f}, {run.high:.2f}].")
    if dry_run:
        say("\nDry run: nothing was run or written.")
        return record
    write_record(record, record_path)
    _write_plot(record, project / PLOT)
    say(f"\nWrote {RECORD} and {PLOT}.")
    return record


def _write_plot(record: ScalingRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(scaling_svg(record), path)
