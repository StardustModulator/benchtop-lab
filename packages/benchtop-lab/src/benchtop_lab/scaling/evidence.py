# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What the scaling experiment's files say, and whether they bear one size out (ADR-057).

The record `outputs/scaling.json` only says where to look. `check_run` asks the files themselves: the
practice grade's `results.json` (project, suite, seeds, successes, the checkpoint it graded and its weights),
the checkpoint's `train_config.json` (policy type, steps, batch size, dataset) and the dataset's
`meta/info.json` (episodes). Every file it reads must resolve inside the hand-in folder, symbolic links
included. The P3 checker counts a size only when `check_run` finds no problem, and the scaling script keeps a
finished size only on the same condition.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import file_sha256, load_results, load_rubric
from benchtop_grade.episode import suite_seeds
from benchtop_lab.scaling.commands import POLICY_TYPE, PRACTICE_SUITE, Recipe, SizePlan
from benchtop_lab.scaling.record import ScalingRun

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from benchtop_grade.models import Results, Suite, SuiteResult

__all__ = [
    "PROJECT",
    "CheckpointFacts",
    "RunCheck",
    "check_run",
    "checkpoint_facts",
    "dataset_size",
    "inside",
    "measured_run",
    "practice_grade",
    "practice_suite",
    "same_checkpoint",
    "training_problem",
]

PROJECT: Final = "p3_first_policy"
WEIGHTS: Final = "model.safetensors"


def inside(base: Path, relative: str) -> Path | None:
    """`base / relative`, or `None` when it resolves outside `base` (an absolute path, `..` or a link)."""
    path = base / relative
    try:
        path.resolve().relative_to(base.resolve())
    except (OSError, RuntimeError, ValueError):
        return None
    return path


MAX_JSON_BYTES: Final = 16 * 1024 * 1024
"""The largest grade, `train_config.json` or `meta/info.json` read from a hand-in (as P0's checker)."""


def _too_large(path: Path) -> bool:
    try:
        return path.stat().st_size > MAX_JSON_BYTES
    except OSError:
        return False  # a missing or unreadable file is reported by the read that follows


def _read_json(path: Path) -> dict[str, object]:
    if _too_large(path):
        msg = f"{path} is larger than {MAX_JSON_BYTES:,} bytes"
        raise ValueError(msg)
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
    """`(episodes, frames)` from a LeRobot dataset's `meta/info.json`, or `None` when it has none.

    Raises:
        ValueError: If `meta/info.json` exists but has no whole `total_episodes` and `total_frames`.
    """
    info = folder / "meta" / "info.json"
    if not info.is_file():
        return None
    data = _read_json(info)
    episodes, frames = data.get("total_episodes"), data.get("total_frames")
    if (
        not isinstance(episodes, int)
        or not isinstance(frames, int)
        or isinstance(episodes, bool)  # JSON `true` is an int in Python
        or isinstance(frames, bool)
    ):
        msg = f"{info} has no whole total_episodes and total_frames"
        raise ValueError(msg)
    return episodes, frames


@dataclass(frozen=True)
class CheckpointFacts:
    """What a checkpoint's `train_config.json` says about its training."""

    dataset: str
    steps: int
    batch_size: int
    policy_type: str | None = None


def checkpoint_facts(checkpoint: Path) -> CheckpointFacts:
    """Read the dataset folder, steps, batch size and policy type a `pretrained_model` was trained with.

    Raises:
        ValueError: If `train_config.json` is missing or lacks the dataset, steps or batch size.
    """
    data = _read_json(checkpoint / "train_config.json")
    dataset, policy = data.get("dataset"), data.get("policy")
    root = dataset.get("root") if isinstance(dataset, dict) else None
    kind = policy.get("type") if isinstance(policy, dict) else None
    steps, batch = data.get("steps"), data.get("batch_size")
    if not isinstance(root, str) or not isinstance(steps, int) or not isinstance(batch, int):
        msg = f"{checkpoint / 'train_config.json'} has no dataset.root, steps and batch_size"
        raise ValueError(msg)
    return CheckpointFacts(
        dataset=root, steps=steps, batch_size=batch, policy_type=kind if isinstance(kind, str) else None
    )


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


def practice_suite(project: Path) -> Suite:
    """The project rubric's practice suite, with the rubric's task filled in.

    Raises:
        BenchtopError: If the rubric cannot be read or has no practice suite.
    """
    rubric = load_rubric(project / "rubric.yaml")
    suite = next((suite for suite in rubric.suites if suite.id == PRACTICE_SUITE), None)
    if suite is None:
        raise BenchtopError(
            f"{project / 'rubric.yaml'} has no `{PRACTICE_SUITE}` suite.",
            cause="The scaling experiment practice-grades every size on it; the rubric was edited.",
            fix="Restore rubric.yaml from the repository (git checkout -- rubric.yaml).",
        )
    return suite.model_copy(update={"task": suite.task or rubric.task})


@dataclass(frozen=True)
class RunCheck:
    """The verdict on one size: `problem` is `None` when its files bear it out.

    Attributes:
        problem: One short reason the size does not count, or `None`.
        graded_at: When its grade's `results.json` was written, once the grade could be read.
    """

    problem: str | None
    graded_at: datetime | None = None


def _suite_problem(suite: SuiteResult, expected: Suite, results: Results) -> str | None:
    if (suite.task, suite.split, suite.region, suite.perturbation) != (
        expected.task,
        expected.split,
        expected.region,
        expected.perturbation,
    ):
        return "its grade did not run the rubric's practice suite (another task, split or perturbation)"
    if suite.n != expected.episodes:
        return f"its practice grade ran {suite.n} episodes, not the rubric's {expected.episodes}"
    seeds = suite_seeds(expected.split, expected.task or suite.task, expected.episodes, results.exam_salt)
    if [episode.seed for episode in suite.episodes] != seeds:
        return "its practice grade did not run the rubric's practice seeds"
    return None


def _grade_problem(hand_in: Path, run: ScalingRun, results: Results, expected: Suite) -> str | None:
    """Why the grade does not bear out the run's successes, or `None`."""
    if results.project != PROJECT:
        return f"its grade {run.results} is of project {results.project}"
    suite = practice_grade(results, hand_in, run.checkpoint)
    if suite is None:
        return f"{run.results} has no practice grade of {run.checkpoint}"
    problem = _suite_problem(suite, expected, results)
    if problem is not None:
        return problem
    if suite.successes != run.successes:
        return f"the record says {run.successes} successes but its grade has {suite.successes}"
    graded = {
        policy.checkpoint_sha256
        for policy in results.policies
        if same_checkpoint(hand_in, policy.ref, run.checkpoint)
    }
    weights = inside(hand_in, f"{run.checkpoint}/{WEIGHTS}")
    if weights is None or not weights.is_file() or file_sha256(weights) not in graded:
        return f"the weights in {run.checkpoint} are not the ones its grade graded"
    return None


def training_problem(  # noqa: PLR0911  (one return per problem)
    hand_in: Path, checkpoint: str, demonstrations: int, recipe: Recipe
) -> str | None:
    """Why a checkpoint was not trained with `recipe` on `demonstrations` demonstrations, or `None` if it was.

    Args:
        hand_in: The folder `checkpoint` and the dataset it names are relative to.
        checkpoint: The `pretrained_model` folder, relative to `hand_in`.
        demonstrations: How many demonstrations its dataset must hold.
        recipe: The training recipe it must have used.

    Returns:
        The problem, as a clause ("its checkpoint was trained on 50 demonstrations (…)"), or `None`.
    """
    if inside(hand_in, f"{checkpoint}/train_config.json") is None:
        return "its files point outside the hand-in folder"
    try:
        facts = checkpoint_facts(hand_in / checkpoint)
    except ValueError:
        return f"{checkpoint} has no readable train_config.json"
    if (facts.policy_type, facts.steps, facts.batch_size) != (POLICY_TYPE, recipe.steps, recipe.batch_size):
        kind = f"`{facts.policy_type}`" if facts.policy_type else "unknown"
        return (
            f"its checkpoint's policy type is {kind}, trained for {facts.steps:,} "
            f"steps of {facts.batch_size}, not chapter 2's {POLICY_TYPE} recipe ({recipe.steps:,} steps of "
            f"{recipe.batch_size})"
        )
    dataset = inside(hand_in, facts.dataset)
    if dataset is None or inside(hand_in, f"{facts.dataset}/meta/info.json") is None:
        return f"its training dataset {facts.dataset} is outside the hand-in folder"
    try:
        size = dataset_size(dataset)
    except ValueError:
        size = None
    if size is None:
        return f"its training dataset {facts.dataset} is missing"
    if size[0] != demonstrations:
        return f"its checkpoint was trained on {size[0]} demonstrations ({facts.dataset})"
    return None


def check_run(hand_in: Path, run: ScalingRun, expected: Suite, recipe: Recipe | None = None) -> RunCheck:
    """Check one size of the record against the files it names.

    Args:
        hand_in: The folder the record's paths are relative to.
        run: One entry of `outputs/scaling.json`.
        expected: The rubric's practice suite (`practice_suite`).
        recipe: The training recipe every size must use; chapter 2's by default.

    Returns:
        The verdict, with the grade's time when the grade could be read.
    """
    results_path = inside(hand_in, run.results)
    if results_path is None or inside(hand_in, run.checkpoint) is None:
        return RunCheck("its files point outside the hand-in folder")
    if not results_path.is_file():
        return RunCheck(f"its grade {run.results} is missing")
    if _too_large(results_path):
        return RunCheck(f"its grade {run.results} is larger than {MAX_JSON_BYTES:,} bytes")
    try:
        results = load_results(results_path)
    except BenchtopError:
        return RunCheck(f"its grade {run.results} is not a valid results.json")
    problem = _grade_problem(hand_in, run, results, expected) or training_problem(
        hand_in, run.checkpoint, run.demonstrations, recipe or Recipe()
    )
    return RunCheck(problem, results.created_at_utc)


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
