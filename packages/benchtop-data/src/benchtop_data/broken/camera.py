# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Camera problems (D13–D15): planted in the filmed frames, after the joint data are final."""

from typing import Final

from benchtop_data.broken.draft import Draft
from benchtop_data.synthetic_video import CameraPose, film_episode, frozen, with_gain

__all__ = ["FILM_SEED", "camera_moved", "exposure_jump", "frozen_frames"]

FILM_SEED: Final = 5
"""Seed of the filmed frames' sensor noise."""


def camera_moved(draft: Draft, positions: tuple[int, ...]) -> None:
    """Re-film these episodes with the camera knocked 4% of the image width sideways (D13)."""
    for position in positions:
        draft.frames[position] = film_episode(
            draft.dataset, position, pose=CameraPose(shift_x=0.04), seed=FILM_SEED
        )
        draft.refilmed.add(position)


def exposure_jump(draft: Draft, positions: tuple[int, ...]) -> None:
    """Brighten every frame of these episodes by 60%, as a jump in auto-exposure does (D14)."""
    for position in positions:
        draft.frames[position] = with_gain(draft.frames[position], [1.6] * len(draft.frames[position]))
        draft.refilmed.add(position)


def frozen_frames(draft: Draft, positions: tuple[int, ...]) -> None:
    """Repeat one frame for half a second a third of the way into these episodes (D15)."""
    for position in positions:
        start = len(draft.frames[position]) // 3
        draft.frames[position] = frozen(draft.frames[position], start, start + 15)  # stalled for 0.5 s
        draft.refilmed.add(position)
