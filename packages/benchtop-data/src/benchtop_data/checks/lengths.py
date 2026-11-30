# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D3 · Episode length outliers: abandoned (very short) and overly long episodes.

Lengths are compared on a log scale with the median and the median absolute deviation (MAD), which a few
outliers cannot drag along: an episode is an outlier when its robust z-score `0.6745 × |log L − median| / MAD`
exceeds `robust_z` (Iglewicz and Hoaglin's 3.5) and its length is more than `min_relative_deviation` away from
the median length, so tightly clustered lengths do not flag episodes a few frames longer than the rest.
"""

import math
from typing import Final, override

import numpy as np

from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset, EpisodeData
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["LengthCheck", "length_outliers"]

_MAD_TO_SIGMA: Final = 0.6745
_MIN_FRAMES: Final = 2


def length_outliers(
    lengths: list[int], *, robust_z: float, min_relative_deviation: float
) -> tuple[list[int], list[int]]:
    """Find unusually short and unusually long lengths.

    Args:
        lengths: Episode lengths in frames (all positive).
        robust_z: Robust z-score above which a length is an outlier.
        min_relative_deviation: Smallest relative difference from the median that counts.

    Returns:
        Positions (into `lengths`) of the short outliers and of the long outliers.
    """
    logs = np.log(np.asarray(lengths, np.float64))
    centre = float(np.median(logs))
    mad = float(np.median(np.abs(logs - centre)))
    median_length = math.exp(centre)
    short: list[int] = []
    long: list[int] = []
    for position, (length, value) in enumerate(zip(lengths, logs, strict=True)):
        deviation = abs(length - median_length) / median_length
        z = math.inf if mad == 0 else _MAD_TO_SIGMA * abs(value - centre) / mad
        if deviation > min_relative_deviation and z > robust_z:
            (short if length < median_length else long).append(position)
    return short, long


class LengthCheck(Check):
    """D3: episodes much shorter or longer than the rest, and episodes too short to learn from."""

    id = "D3"
    title = "Episode length outliers"
    catches = "Abandoned or overly long episodes"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        return "the dataset has no episodes (see D1)" if not dataset.episodes else None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.lengths
        findings = []
        empty = [e.index for e in dataset.episodes if e.length < _MIN_FRAMES]
        if empty:
            findings.append(
                self.finding(
                    dataset,
                    Severity.ERROR,
                    "Empty or single-frame episodes",
                    detail=f"{episode_list(empty)} {'has' if len(empty) == 1 else 'have'} fewer than "
                    f"{_MIN_FRAMES} frames, so no action has a following state.",
                    fix="delete those episodes (lerobot-edit-dataset --operation.type delete_episodes).",
                    episodes=empty,
                )
            )
        usable = [e for e in dataset.episodes if e.length >= _MIN_FRAMES]
        min_frames = settings.min_length_s * dataset.fps if dataset.fps > 0 else 0.0
        brief = [e.index for e in usable if e.length < min_frames]
        if brief:
            findings.append(
                self.finding(
                    dataset,
                    Severity.WARNING,
                    f"Episodes shorter than {number(settings.min_length_s)} s",
                    detail=f"{episode_list(brief)} last fewer than {number(min_frames, 0)} frames; usually a "
                    "recording that was stopped by accident.",
                    fix="watch them (lerobot-dataset-viz) and delete the ones that were abandoned.",
                    episodes=brief,
                )
            )
        if len(usable) < settings.min_episodes:
            findings.append(
                self.finding(
                    dataset,
                    Severity.INFO,
                    "Too few episodes to look for length outliers",
                    detail=f"Outliers need at least {plural(settings.min_episodes, 'episode')}; this dataset "
                    f"has {len(usable)} usable.",
                    fix="nothing to do; record more episodes for a useful dataset anyway.",
                )
            )
            return findings
        lengths = [e.length for e in usable]
        short, long = length_outliers(
            lengths, robust_z=settings.robust_z, min_relative_deviation=settings.min_relative_deviation
        )
        median = float(np.median(lengths))
        seconds = median / dataset.fps if dataset.fps > 0 else math.nan
        typical = f"the median is {number(median, 0)} frames ({number(seconds, 1)} s)"
        flagged_short = [i for i in (usable[p].index for p in short) if i not in brief]
        if flagged_short:
            findings.append(
                self.finding(
                    dataset,
                    Severity.WARNING,
                    "Unusually short episodes (abandoned?)",
                    detail=f"{episode_list(flagged_short)}: {_lengths(usable, short)}; {typical}.",
                    fix="watch them and delete the ones where the task was not finished.",
                    episodes=flagged_short,
                )
            )
        if long:
            findings.append(
                self.finding(
                    dataset,
                    Severity.WARNING,
                    "Unusually long episodes",
                    detail=f"{episode_list([usable[p].index for p in long])}: {_lengths(usable, long)}; "
                    f"{typical}. Long episodes often contain retries or a forgotten stop.",
                    fix="watch them; trim or delete episodes with retries or idle time at the end.",
                    episodes=[usable[p].index for p in long],
                )
            )
        return findings


def _lengths(episodes: list[EpisodeData], positions: list[int], limit: int = 5) -> str:
    values = [episodes[p].length for p in positions]
    shown = ", ".join(map(str, values[:limit])) + (", …" if len(values) > limit else "")
    return f"{shown} frames"
