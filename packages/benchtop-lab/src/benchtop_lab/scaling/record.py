# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The scaling experiment's record (`outputs/scaling.json`) and the learner's predictions.

P3's scaling experiment (chapter 7) trains the same MLP recipe on 25, 50 and 100 demonstrations and
practice-grades each. Before a size is graded, its prediction is read from the `scaling_prediction` section of
`reflections.md`, one line per size:

    - 25 demonstrations: 4 of 30

The record keeps, per size, the prediction and when it was read, where the dataset, checkpoint and grade are,
and what the grade measured. The P3 checker re-measures the rubric's checks from these paths, so a value
typed into the record by hand counts for nothing.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import write_text_atomic
from benchtop_grade.submission import parse_reflections

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "MAX_RECORD_BYTES",
    "PREDICTION_SECTION",
    "RECORD",
    "PredictionError",
    "ScalingRecord",
    "ScalingRun",
    "parse_predictions",
    "read_record",
    "utc_now",
    "write_record",
]

RECORD: Final = "outputs/scaling.json"
"""Where the record lives, relative to the project folder (the rubric's `scaling_results` artifact)."""
PREDICTION_SECTION: Final = "scaling_prediction"
"""The reflection whose lines hold the predictions."""
MAX_RECORD_BYTES: Final = 1024 * 1024
_LINE: Final = re.compile(
    r"^\s*(?:[-*+]\s*)?(?P<size>\d[\d,]*)\s*demonstrations?\s*[:=]\s*(?P<successes>\d+)\s*"
    r"(?:of|out\s+of|/)\s*(?P<episodes>\d+)\b",
    re.IGNORECASE | re.MULTILINE,
)

Count = Annotated[int, Field(ge=0)]
Rate = Annotated[float, Field(ge=0.0, le=1.0)]
RelativePath = Annotated[str, Field(min_length=1, max_length=500)]


class PredictionError(BenchtopError):
    """The `scaling_prediction` section cannot be read as one prediction per size."""


def utc_now() -> datetime:
    """The current time, timezone-aware in UTC (the record's clock)."""
    return datetime.now(UTC)


class ScalingRun(BaseModel):
    """One dataset size of the experiment: what was predicted, trained and measured.

    Attributes:
        demonstrations: Episodes in the training dataset.
        prediction: Predicted practice successes, read from `reflections.md` just before the grade started;
            `None` for a point that was not predicted (chapter 2's policy, whose practice grade chapter 3
            already showed).
        predicted_at_utc: When the prediction was read; `None` without a prediction.
        dataset: The dataset folder, relative to the project folder.
        checkpoint: The trained `pretrained_model` folder, relative to the project folder.
        results: The practice grade's `results.json`, relative to the project folder.
        steps: Training steps of the checkpoint.
        batch_size: Samples per training step.
        frames: Frames in the dataset (`steps × batch_size / frames` is how often each frame was seen).
        successes: Practice successes.
        episodes: Practice episodes graded.
        rate: `successes / episodes`.
        low: Wilson 95% lower bound of the rate.
        high: Wilson 95% upper bound of the rate.
        graded_at_utc: When the grade's results were written.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    demonstrations: Annotated[int, Field(ge=1)]
    prediction: Count | None
    predicted_at_utc: AwareDatetime | None
    dataset: RelativePath
    checkpoint: RelativePath
    results: RelativePath
    steps: Annotated[int, Field(ge=1)]
    batch_size: Annotated[int, Field(ge=1)]
    frames: Annotated[int, Field(ge=1)]
    successes: Count
    episodes: Annotated[int, Field(ge=1)]
    rate: Rate
    low: Rate
    high: Rate
    graded_at_utc: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> ScalingRun:
        if self.successes > self.episodes:
            msg = f"{self.successes} successes out of {self.episodes} episodes"
            raise ValueError(msg)
        if (self.prediction is None) != (self.predicted_at_utc is None):
            msg = "prediction and predicted_at_utc must both be set or both be null"
            raise ValueError(msg)
        if self.prediction is not None and self.prediction > self.episodes:
            msg = f"a prediction of {self.prediction} out of {self.episodes} episodes"
            raise ValueError(msg)
        if not self.low <= self.rate <= self.high:
            msg = f"the rate {self.rate} lies outside its interval [{self.low}, {self.high}]"
            raise ValueError(msg)
        return self

    @property
    def passes(self) -> float:
        """How many times training saw each frame, on average (`steps × batch_size / frames`)."""
        return self.steps * self.batch_size / self.frames


class ScalingRecord(BaseModel):
    """`outputs/scaling.json`: every size of the experiment, smallest first.

    Attributes:
        schema_version: Always 1.
        project: The project id.
        task: The task trained and graded.
        suite: The rubric suite each size was graded on.
        runs: One entry per dataset size, by increasing size, at most one per size.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    project: Literal["p3_first_policy"] = "p3_first_policy"
    task: Literal["pick_place"] = "pick_place"
    suite: Literal["practice"] = "practice"
    runs: list[ScalingRun] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ordered(self) -> ScalingRecord:
        sizes = [run.demonstrations for run in self.runs]
        if sizes != sorted(set(sizes)):
            msg = f"runs must have distinct sizes in increasing order, not {sizes}"
            raise ValueError(msg)
        return self

    def run_for(self, demonstrations: int) -> ScalingRun | None:
        """The run of one size, or `None`."""
        return next((run for run in self.runs if run.demonstrations == demonstrations), None)

    def with_run(self, run: ScalingRun) -> ScalingRecord:
        """A copy with `run` added, replacing any earlier run of the same size."""
        runs = [old for old in self.runs if old.demonstrations != run.demonstrations] + [run]
        return self.model_copy(update={"runs": sorted(runs, key=lambda item: item.demonstrations)})


def parse_predictions(reflections: str, *, episodes: int) -> dict[int, int]:
    r"""Read the predictions from the `scaling_prediction` section of `reflections.md`.

    Each line `- N demonstrations: K of E` predicts K successes out of E practice episodes for a dataset of N
    demonstrations; the rest of the section (the reasons) is ignored, as are HTML comments.

    Args:
        reflections: The text of `reflections.md`.
        episodes: The practice suite's episode count; every prediction must be out of it.

    Returns:
        Size → predicted successes; empty when the section is missing or has no prediction lines.

    Raises:
        PredictionError: If a line is out of a different number of episodes, predicts more successes than
            episodes, or one size is predicted twice with different numbers.

    Examples:
        >>> parse_predictions("## scaling_prediction\n- 25 demonstrations: 4 of 30\n", episodes=30)
        {25: 4}
    """
    section = parse_reflections(reflections).get(PREDICTION_SECTION, "")
    found: dict[int, int] = {}
    for match in _LINE.finditer(section):
        size = int(match["size"].replace(",", ""))
        successes, out_of = int(match["successes"]), int(match["episodes"])
        line = match.group(0).strip()
        if out_of != episodes:
            raise PredictionError(
                f"The prediction `{line}` is out of {out_of} episodes; the practice suite has {episodes}.",
                cause="Each size is graded on the rubric's practice suite.",
                fix=f"Write it as `- {size} demonstrations: <successes> of {episodes}` in reflections.md.",
            )
        if successes > episodes:
            raise PredictionError(
                f"The prediction `{line}` has more successes than episodes.",
                cause="A typo in the number of successes.",
                fix=f"Predict between 0 and {episodes} successes for {size} demonstrations.",
            )
        if found.get(size, successes) != successes:
            raise PredictionError(
                f"reflections.md predicts two different numbers for {size} demonstrations.",
                cause="An old prediction line was left in the scaling_prediction section.",
                fix=f"Keep one line for {size} demonstrations, the one you wrote before any run.",
            )
        found[size] = successes
    return found


def read_record(path: Path) -> ScalingRecord | None:
    """Read `outputs/scaling.json`, or `None` when it does not exist.

    Raises:
        BenchtopError: If the file exists but is not a valid record.
    """
    if not path.exists():
        return None
    try:
        if path.stat().st_size > MAX_RECORD_BYTES:
            msg = f"it is larger than {MAX_RECORD_BYTES:,} bytes"
            raise ValueError(msg)
        return ScalingRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, ValueError, ValidationError) as error:
        first = str(error).splitlines()[0]
        raise BenchtopError(
            f"{path} is not a scaling record ({first}).",
            cause="The file was edited by hand or written by another program.",
            fix=(
                f"Delete {path} and the outputs/scaling/grade-N folders, then run the scaling script again: "
                "it grades each size again just after reading its prediction (a finished grade it finds is "
                "recorded, but a prediction read after it does not count)."
            ),
        ) from error


def write_record(record: ScalingRecord, path: Path) -> None:
    """Write the record as indented JSON, atomically (a crash never leaves half a file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(record.model_dump_json(indent=2) + "\n", path)
