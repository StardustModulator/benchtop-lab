# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A dataset being broken (`Draft`) and the types the planters share."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from benchtop_data.dataset import DoctorDataset, EpisodeData
from benchtop_data.synthetic import SUCCESS

__all__ = ["LAG", "Draft", "FloatArray", "Need", "Plant", "UInt8Array"]

type FloatArray = npt.NDArray[np.float64]
type UInt8Array = npt.NDArray[np.uint8]
type Need = Literal["positions", "video", "reference"]
"""What a problem needs besides state, action, success labels and statistics (which every dataset has)."""

LAG: Final = 2
_FPS: Final = 30.0


@dataclass(slots=True)
class Draft:
    """A dataset being broken: its episodes by position, and its camera frames once filmed."""

    dataset: DoctorDataset
    rng: np.random.Generator
    frames: list[list[UInt8Array]] = field(default_factory=list)
    refilmed: set[int] = field(default_factory=set)
    stale_stats: bool = False

    def episode(self, position: int) -> EpisodeData:
        """The episode at a position."""
        return self.dataset.episodes[position]

    def put(self, position: int, episode: EpisodeData) -> None:
        """Replace the episode at a position."""
        episodes = list(self.dataset.episodes)
        episodes[position] = episode
        self.dataset = replace(self.dataset, episodes=tuple(episodes))

    def columns(self, position: int, **values: FloatArray) -> None:
        """Replace some feature arrays of the episode at a position."""
        episode = self.episode(position)
        self.put(position, replace(episode, values=MappingProxyType({**episode.values, **values})))

    def resize(self, position: int, rows: npt.NDArray[np.intp]) -> None:
        """Keep (or repeat) these rows of an episode, restamped at the frame rate; success stays last."""
        episode = self.episode(position)
        values = {name: array[rows] for name, array in episode.values.items()}
        if SUCCESS in values:
            values[SUCCESS] = np.zeros_like(values[SUCCESS])
            values[SUCCESS][-1] = 1.0
        frames = len(rows)
        self.put(
            position,
            replace(
                episode,
                declared_length=frames,
                timestamp=np.arange(frames, dtype=np.float32).astype(np.float64) / self.dataset.fps,
                frame_index=np.arange(frames, dtype=np.int64),
                values=MappingProxyType(values),
            ),
        )


type Plant = Callable[[Draft, tuple[int, ...]], None]
"""A planter: changes a draft in place, in the episodes (positions) it is given."""
