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

from benchtop_data.checks._text import delete_command, episode_list, number, plural, verb
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset, EpisodeData
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["LengthCheck", "length_outliers"]

_MAD_TO_SIGMA: Final = 0.6745
_MIN_FRAMES: Final = 2
_KEEP: Final = " (add --new_repo_id <name> to write a copy and keep the original)"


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
        fps = dataset.fps if math.isfinite(dataset.fps) and dataset.fps > 0 else None
        findings = []
        empty = [e.index for e in dataset.episodes if e.length < _MIN_FRAMES]
        if empty:
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "Empty or single-frame episodes",
                    detail=f"{episode_list(empty)} {verb(len(empty), 'has', 'have')} fewer than "
                    f"{_MIN_FRAMES} frames, so no action has a following state.",
                    fix=f"delete them: {delete_command(dataset.repo_id, dataset.path, empty)}{_KEEP}",
                    episodes=empty,
                )
            )
        usable = [e for e in dataset.episodes if e.length >= _MIN_FRAMES]
        min_frames = settings.min_length_s * fps if fps else 0.0
        brief = [e.index for e in usable if e.length < min_frames]
        if brief:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"Episodes shorter than {number(settings.min_length_s)}\u00a0s",
                    detail=f"{episode_list(brief)} {verb(len(brief), 'lasts', 'last')} fewer than "
                    f"{number(math.ceil(min_frames), 0)} frames; usually a recording stopped by accident.",
                    fix="watch them (lerobot-dataset-viz) and delete the abandoned ones: "
                    f"{delete_command(dataset.repo_id, dataset.path, brief)}{_KEEP}",
                    episodes=brief,
                )
            )
        if len(usable) < settings.min_episodes:
            findings.append(
                self.finding(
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
        typical = f"the median is {number(median, 0)} frames" + (
            f" ({number(median / fps, 1)}\u00a0s)" if fps else ""
        )
        short = [p for p in short if usable[p].index not in brief]  # already reported as too short
        if short:
            episodes = [usable[p].index for p in short]
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Unusually short episodes (abandoned?)",
                    detail=f"{episode_list(episodes)}: {_lengths(usable, short)}; {typical}.",
                    fix="watch them and delete the ones where the task was not finished: "
                    f"{delete_command(dataset.repo_id, dataset.path, episodes)}{_KEEP}",
                    episodes=episodes,
                )
            )
        if long:
            episodes = [usable[p].index for p in long]
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Unusually long episodes",
                    detail=f"{episode_list(episodes)}: {_lengths(usable, long)}; {typical}. Long episodes "
                    "often contain retries or a forgotten stop.",
                    fix="watch them (lerobot-dataset-viz); trim or delete those with retries or idle time.",
                    episodes=episodes,
                )
            )
        return findings


def _lengths(episodes: list[EpisodeData], positions: list[int], limit: int = 5) -> str:
    values = [episodes[p].length for p in positions]
    shown = ", ".join(map(str, values[:limit])) + (", …" if len(values) > limit else "")
    return f"{shown} frames"
