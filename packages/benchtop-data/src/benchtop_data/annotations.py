# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Labels a person adds to a dataset after recording it, kept in a JSON file beside it.

A real recording cannot tell by itself whether an episode succeeded, so the person who recorded it writes an
annotations file (`dataset-annotations.schema.json`):

```json
{
  "schema_version": 1,
  "dataset": "mei/so101_pick_cube",
  "episodes": [
    {"episode_index": 0, "success": true},
    {"episode_index": 1, "success": false, "note": "dropped the cube"}
  ]
}
```

For workspace coverage (D11) on a real robot, the file can also say where each object started, measured on
the first frame in metres in a frame fixed to the table (a printed mat, say), and the area they should cover:

```json
{
  "schema_version": 1,
  "workspace": {"kind": "rectangle", "x": [0.0, 0.3], "y": [0.0, 0.3]},
  "episodes": [
    {"episode_index": 0, "success": true, "start_positions": {"cube": [0.05, 0.25]}}
  ]
}
```

The doctor reads it when given (`diagnose(..., annotations="annotations.json")`). Episode indices refer to
the dataset as it is now: deleting episodes with `lerobot-edit-dataset` renumbers the rest, so update the file
too.
"""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import StrictModel, VersionedModel, parse_document
from benchtop_data.coverage import CoverageArea

__all__ = ["DatasetAnnotations", "EpisodeAnnotation", "load_annotations"]

_FIX: Final = (
    "compare the file with docs/reference/schemas/dataset-annotations.schema.json and the example in the "
    "dataset doctor reference (section D9)."
)


class EpisodeAnnotation(StrictModel):
    """What a person recorded about one episode.

    Attributes:
        episode_index: The episode's `episode_index` in the dataset.
        success: Whether the episode achieved the task; `null` when nobody judged it.
        note: Free text, e.g. what went wrong.
        start_positions: Where each object was at the start of the episode: object name → `(x, y)` in metres,
            in the frame of the file's `workspace` (D11).
    """

    episode_index: int = Field(ge=0)
    success: bool | None = None
    note: str = ""
    start_positions: Mapping[str, tuple[float, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _named(self) -> Self:
        if any(not name.strip() for name in self.start_positions):
            msg = '`start_positions` needs a name for every object, e.g. {"cube": [0.21, -0.03]}'
            raise ValueError(msg)
        return self


class DatasetAnnotations(VersionedModel):
    """Labels for a dataset's episodes, written by a person after recording.

    Attributes:
        schema_version: Format version of this file.
        dataset: The Hub id or folder the labels belong to (for people; the doctor does not check it).
        episodes: One entry per labelled episode, each episode at most once.
        workspace: The area the objects' start positions should cover, in the same frame as
            `start_positions` (D11); without it, D11 only reports the area the starts span.
    """

    schema_version: Literal[1] = 1
    dataset: str | None = None
    episodes: tuple[EpisodeAnnotation, ...] = ()
    workspace: CoverageArea | None = None

    @model_validator(mode="after")
    def _unique(self) -> Self:
        counts = Counter(episode.episode_index for episode in self.episodes)
        repeated = sorted(index for index, count in counts.items() if count > 1)
        if repeated:
            msg = f"episodes {repeated} are annotated more than once; keep one entry per episode"
            raise ValueError(msg)
        return self

    def start_positions(self) -> Mapping[int, Mapping[str, tuple[float, float]]]:
        """Episode index → object → `(x, y)`, for the episodes whose start positions were recorded."""
        return {e.episode_index: e.start_positions for e in self.episodes if e.start_positions}

    def success_labels(self) -> Mapping[int, bool]:
        """Episode index → success, for the episodes that were judged."""
        return {e.episode_index: e.success for e in self.episodes if e.success is not None}


def load_annotations(path: str | Path) -> DatasetAnnotations:
    """Read an annotations file.

    Args:
        path: The JSON file.

    Returns:
        The annotations.

    Raises:
        BenchtopError: If the file cannot be read or is not a valid annotations file.
    """
    location = Path(path)
    try:
        text = location.read_text(encoding="utf-8")
    except OSError as error:
        raise BenchtopError(
            f"Cannot read the annotations file {location}.",
            cause=f"{error.strerror or error} (a wrong path, or the file is elsewhere).",
            fix="check the path, or leave annotations out to diagnose the dataset without them.",
        ) from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise BenchtopError(
            f"{location} is not valid JSON (line {error.lineno}, column {error.colno}: {error.msg}).",
            cause="a typo in the hand-written file, such as a trailing comma or a missing quote.",
            fix=_FIX,
        ) from error
    return parse_document(DatasetAnnotations, data, source=str(location), fix=_FIX)
