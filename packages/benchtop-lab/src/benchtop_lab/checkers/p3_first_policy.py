# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's checker: measure the scaling experiment's two checks from the files it left (ADR-056).

- `scaling_sizes` counts the sizes in `outputs/scaling.json` whose practice grade (`results.json`) graded
  that size's checkpoint, with the same weights, on the rubric's practice suite, and whose checkpoint was
  trained on a dataset of that many demonstrations.
- `scaling_predicted` counts those of them whose prediction was read before the grade's results were written
  and still matches the `scaling_prediction` section of `reflections.md`.

The record only says where to look: the counts come from the grades, the checkpoints' weights and
`train_config.json`, and the datasets' `meta/info.json`, so a number typed into `scaling.json` by hand counts
for nothing. The checker reads files only, all inside the hand-in folder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import file_sha256, load_results, load_rubric
from benchtop_lab.checkers import Measured, Measurement
from benchtop_lab.scaling.experiment import (
    PRACTICE_SUITE,
    checkpoint_facts,
    dataset_size,
    inside,
    practice_grade,
    same_checkpoint,
)
from benchtop_lab.scaling.record import (
    PREDICTION_SECTION,
    RECORD,
    ScalingRun,
    parse_predictions,
    read_record,
)

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.models import Results

__all__ = ["PROJECT", "RERUN", "measure", "verify_run"]

PROJECT: Final = "p3_first_policy"
RERUN: Final = "Run the scaling script in the project folder: `uv run python starter/scaling.py` (chapter 7)."
_REFLECTIONS: Final = "reflections.md"
_MAX_REFLECTIONS: Final = 1024 * 1024
_WEIGHTS: Final = "model.safetensors"


def _practice_episodes(project: Path) -> int:
    rubric = load_rubric(project / "rubric.yaml")
    return next((suite.episodes for suite in rubric.suites if suite.id == PRACTICE_SUITE), 30)


def _grade_problem(hand_in: Path, run: ScalingRun, results: Results, episodes: int) -> str | None:
    """Why the grade does not bear out the run's successes, or `None`."""
    if results.project != PROJECT:
        return f"its grade {run.results} is of project {results.project}"
    suite = practice_grade(results, hand_in, run.checkpoint)
    if suite is None:
        return f"{run.results} has no practice grade of {run.checkpoint}"
    if suite.n != episodes:
        return f"its practice grade ran {suite.n} episodes, not the rubric's {episodes}"
    if suite.successes != run.successes:
        return f"the record says {run.successes} successes but its grade has {suite.successes}"
    graded = {
        policy.checkpoint_sha256
        for policy in results.policies
        if same_checkpoint(hand_in, policy.ref, run.checkpoint)
    }
    weights = hand_in / run.checkpoint / _WEIGHTS
    if not weights.is_file() or file_sha256(weights) not in graded:
        return f"the weights in {run.checkpoint} are not the ones its grade graded"
    return None


def _dataset_problem(hand_in: Path, run: ScalingRun) -> str | None:
    """Why the checkpoint was not trained on `run.demonstrations` demonstrations here, or `None`."""
    try:
        facts = checkpoint_facts(hand_in / run.checkpoint)
    except ValueError:
        return f"{run.checkpoint} has no readable train_config.json"
    dataset = inside(hand_in, facts.dataset)
    if dataset is None:
        return f"its training dataset {facts.dataset} is outside the hand-in folder"
    try:
        size = dataset_size(dataset)
    except ValueError:
        size = None
    if size is None:
        return f"its training dataset {facts.dataset} is missing"
    if size[0] != run.demonstrations:
        return f"its checkpoint was trained on {size[0]} demonstrations ({facts.dataset})"
    return None


def verify_run(hand_in: Path, run: ScalingRun, episodes: int) -> str | None:
    """Say why one size of the record does not count, or return `None` when its files bear it out.

    Args:
        hand_in: The hand-in folder the record's paths are relative to.
        run: One entry of `outputs/scaling.json`.
        episodes: The rubric's practice episodes.

    Returns:
        One short reason, or `None`.
    """
    results_path = inside(hand_in, run.results)
    if results_path is None or inside(hand_in, run.checkpoint) is None:
        return "its files point outside the hand-in folder"
    if not results_path.is_file():
        return f"its grade {run.results} is missing"
    try:
        results = load_results(results_path)
    except BenchtopError:
        return f"its grade {run.results} is not a valid results.json"
    return _grade_problem(hand_in, run, results, episodes) or _dataset_problem(hand_in, run)


def _prediction_problem(run: ScalingRun, results_path: Path, current: dict[int, int] | None) -> str | None:
    if run.prediction is None or run.predicted_at_utc is None:
        return "no prediction was read before its grade"
    if run.predicted_at_utc > load_results(results_path).created_at_utc:
        return "its prediction was read after its grade finished"
    if current is None:
        return f"{_REFLECTIONS} cannot be read"
    now = current.get(run.demonstrations)
    if now != run.prediction:
        said = "no prediction" if now is None else f"{now}"
        return f"the prediction read before the grade was {run.prediction}, {_REFLECTIONS} now says {said}"
    return None


def _current_predictions(hand_in: Path, episodes: int) -> dict[int, int] | None:
    path = hand_in / _REFLECTIONS
    try:
        if not path.is_file() or path.stat().st_size > _MAX_REFLECTIONS:
            return None
        return parse_predictions(path.read_text(encoding="utf-8"), episodes=episodes)
    except (OSError, UnicodeDecodeError, BenchtopError):
        return None


def _sizes(values: list[int]) -> str:
    return ", ".join(f"{value:,}" for value in values) or "none"


def measure(project: Path, hand_in: Path) -> Measurement:
    """Measure `scaling_sizes` and `scaling_predicted` from a P3 hand-in.

    Args:
        project: The project folder (its `rubric.yaml` gives the practice suite's episodes).
        hand_in: The learner's folder, holding `outputs/scaling.json` and what it points at.

    Returns:
        Both checks, each with what was counted or why nothing was.
    """
    episodes = _practice_episodes(project)
    try:
        record = read_record(hand_in / RECORD)
    except BenchtopError as error:
        note = f"{error.what} Next: {error.fix}"
        return Measurement((Measured("scaling_sizes", None, note), Measured("scaling_predicted", None, note)))
    if record is None:
        note = f"{RECORD} does not exist. {RERUN}"
        return Measurement((Measured("scaling_sizes", None, note), Measured("scaling_predicted", None, note)))
    counted: list[ScalingRun] = []
    rejected: list[str] = []
    for run in record.runs:
        problem = verify_run(hand_in, run, episodes)
        if problem is None:
            counted.append(run)
        else:
            rejected.append(f"{run.demonstrations:,} not counted: {problem}")
    current = _current_predictions(hand_in, episodes)
    predicted: list[int] = []
    unpredicted: list[str] = []
    for run in counted:
        problem = _prediction_problem(run, hand_in / run.results, current)
        if problem is None:
            predicted.append(run.demonstrations)
        else:
            unpredicted.append(f"{run.demonstrations:,}: {problem}")
    sizes_note = f"Sizes trained and practice-graded, from {RECORD} and the files it names: " + _sizes(
        [run.demonstrations for run in counted]
    )
    sizes_note += "." if not rejected else ". " + "; ".join(rejected) + "."
    predicted_note = (
        f"Sizes predicted in the {PREDICTION_SECTION} section of {_REFLECTIONS} before their grade: "
        + _sizes(predicted)
        + ("." if not unpredicted else ". Not counted: " + "; ".join(unpredicted) + ".")
    )
    return Measurement(
        (
            Measured("scaling_sizes", float(len(counted)), sizes_note),
            Measured("scaling_predicted", float(len(predicted)), predicted_note),
        )
    )
