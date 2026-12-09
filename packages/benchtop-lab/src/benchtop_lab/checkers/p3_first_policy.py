# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's checker: measure the scaling experiment's two checks from the files it left (ADR-056).

- `scaling_sizes` counts the sizes in `outputs/scaling.json` whose files bear them out
  (`benchtop_lab.scaling.evidence.check_run`): the practice grade graded that size's checkpoint, with the
  same weights, on the rubric's practice suite and seeds, and the checkpoint was trained with chapter 2's
  recipe (policy type, steps, batch size) on a dataset of that many demonstrations.
- `scaling_predicted` counts those of them whose prediction was read before the grade's results were written
  and still matches the `scaling_prediction` section of `reflections.md`.

The record only says where to look: the counts come from the grades, the checkpoints' weights and
`train_config.json`, and the datasets' `meta/info.json`, so a number typed into `scaling.json` by hand counts
for nothing. The checker reads files only, all resolving inside the hand-in folder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured, Measurement
from benchtop_lab.scaling.evidence import PROJECT, check_run, practice_suite
from benchtop_lab.scaling.record import (
    PREDICTION_SECTION,
    RECORD,
    ScalingRun,
    parse_predictions,
    read_record,
)

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from benchtop_lab.scaling.commands import Recipe

__all__ = ["PROJECT", "RERUN", "measure"]

RERUN: Final = "Run the scaling script in the project folder: `uv run python starter/scaling.py` (chapter 7)."
_REFLECTIONS: Final = "reflections.md"
_MAX_REFLECTIONS: Final = 1024 * 1024


def _prediction_problem(run: ScalingRun, graded_at: datetime, current: dict[int, int] | str) -> str | None:
    if run.prediction is None or run.predicted_at_utc is None:
        return "no prediction was read before its grade"
    if run.predicted_at_utc > graded_at:
        return "its prediction was read after its grade finished"
    if isinstance(current, str):
        return current
    now = current.get(run.demonstrations)
    if now != run.prediction:
        said = "no prediction" if now is None else f"{now}"
        return f"the prediction read before the grade was {run.prediction}, {_REFLECTIONS} now says {said}"
    return None


def _current_predictions(hand_in: Path, episodes: int) -> dict[int, int] | str:
    """The predictions `reflections.md` holds now, or why they cannot be read (with the fix when known)."""
    path = hand_in / _REFLECTIONS
    try:
        if not path.is_file():
            return f"{_REFLECTIONS} does not exist"
        if path.stat().st_size > _MAX_REFLECTIONS:
            return f"{_REFLECTIONS} is larger than {_MAX_REFLECTIONS:,} bytes"
        return parse_predictions(path.read_text(encoding="utf-8"), episodes=episodes)
    except (OSError, UnicodeDecodeError):
        return f"{_REFLECTIONS} cannot be read as UTF-8 text"
    except BenchtopError as error:  # a PredictionError says which line is wrong and how to write it
        return f"{_REFLECTIONS} cannot be read: {error.what} {error.fix.rstrip('.')}"


def _sizes(values: list[int]) -> str:
    return ", ".join(f"{value:,}" for value in values) or "none"


def measure(project: Path, hand_in: Path, *, recipe: Recipe | None = None) -> Measurement:
    """Measure `scaling_sizes` and `scaling_predicted` from a P3 hand-in.

    Args:
        project: The project folder (its `rubric.yaml` gives the practice suite).
        hand_in: The learner's folder, holding `outputs/scaling.json` and what it points at.
        recipe: The training recipe every size must use; chapter 2's by default (tests pass a tiny one).

    Returns:
        Both checks, each with what was counted or why nothing was.
    """
    try:
        expected = practice_suite(project)
        record = read_record(hand_in / RECORD)
    except BenchtopError as error:
        note = f"{error.what} Next: {error.fix}"
        return Measurement((Measured("scaling_sizes", None, note), Measured("scaling_predicted", None, note)))
    if record is None:
        note = f"{RECORD} does not exist. {RERUN}"
        return Measurement((Measured("scaling_sizes", None, note), Measured("scaling_predicted", None, note)))
    episodes = expected.episodes
    counted: list[tuple[ScalingRun, datetime]] = []
    rejected: list[str] = []
    for run in record.runs:
        verdict = check_run(hand_in, run, expected, recipe)
        if verdict.problem is None and verdict.graded_at is not None:
            counted.append((run, verdict.graded_at))
        else:
            rejected.append(f"{run.demonstrations:,} not counted: {verdict.problem}")
    current = _current_predictions(hand_in, episodes)
    predicted: list[int] = []
    unpredicted: list[str] = []
    for run, graded_at in counted:
        problem = _prediction_problem(run, graded_at, current)
        if problem is None:
            predicted.append(run.demonstrations)
        else:
            unpredicted.append(f"{run.demonstrations:,}: {problem}")
    sizes_note = f"Sizes trained and practice-graded, from {RECORD} and the files it names: " + _sizes(
        [run.demonstrations for run, _ in counted]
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
