# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D4 · Idle frames: static stretches at the start or end of episodes, which teach a policy to wait.

A frame belongs to the idle start while every component of the state and the action is still within a
tolerance of the episode's first frame (the idle end: of its last frame). Comparing with the first frame
rather than the previous one ignores sensor noise without missing a slow creep.
"""

import math
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import episode_list, number
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset, EpisodeData
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.so101 import is_so101

__all__ = ["IdleCheck", "idle_run"]

type FloatArray = npt.NDArray[np.float64]

_MIN_FRAMES: Final = 2


def idle_run(values: FloatArray, tolerance: FloatArray) -> int:
    """Count the leading frames that stay within `tolerance` of the first frame.

    Args:
        values: `(frames, components)` array.
        tolerance: Per-component tolerance, shape `(components,)`.

    Returns:
        The number of leading frames (including the first) whose every component is within tolerance of the
        first frame; `len(values)` when the whole episode is still, 0 for an empty episode.
    """
    if len(values) == 0:
        return 0
    moved = np.any(np.abs(values - values[0]) > tolerance, axis=1)
    return int(np.argmax(moved)) if moved.any() else len(values)


class IdleCheck(Check):
    """D4: the arm should move soon after recording starts, and recording should stop soon after it stops."""

    id = "D4"
    title = "Idle frames"
    catches = "Static stretches at the start or end of episodes (the policy learns to wait)"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        if not dataset.episodes:
            return "the dataset has no episodes (see D1)"
        if not dataset.has(STATE) and not dataset.has(ACTION):
            return f"the dataset has neither {STATE} nor {ACTION} (see D1)"
        if not (math.isfinite(dataset.fps) and dataset.fps > 0):
            return "the metadata frame rate is not a positive number (see D2)"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.idle
        limit = settings.max_idle_s * dataset.fps
        tolerance = self._tolerance(dataset, config)
        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        still: list[int] = []
        for episode in dataset.episodes:
            motion = _motion(episode)
            if motion is None or len(motion) < _MIN_FRAMES:
                continue  # D3 reports empty and single-frame episodes
            lead = idle_run(motion, tolerance)
            if lead == len(motion):
                still.append(episode.index)
                continue
            trail = idle_run(motion[::-1], tolerance)
            if lead > limit:
                starts[episode.index] = lead
            if trail > limit:
                ends[episode.index] = trail
        findings = []
        if still:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Episodes where the arm never moves",
                    detail=f"State and action stay within {self._unit(dataset, config)} of the first frame "
                    f"for the whole of {episode_list(still)}.",
                    fix="delete them; they were recorded with the arm switched off or the teleoperator away.",
                    episodes=still,
                )
            )
        for where, runs in (("start", starts), ("end", ends)):
            if not runs:
                continue
            seconds = np.asarray(list(runs.values()), np.float64) / dataset.fps
            frames = sum(runs.values())
            share = frames / max(1, dataset.n_frames)
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"Idle frames at the {where} of episodes",
                    detail=f"{episode_list(list(runs))} {'is' if len(runs) == 1 else 'are'} still for "
                    f"more than {number(settings.max_idle_s)}\u00a0s at the {where} (median "
                    f"{number(float(np.median(seconds)), 1)}\u00a0s, longest "
                    f"{number(float(seconds.max()), 1)}\u00a0s; "
                    f"{number(share * 100, 1)}% of all frames). "
                    "A policy trained on them learns to wait.",
                    fix=f"trim the still frames at the {where} of each episode (keep about "
                    f"{number(settings.max_idle_s)}\u00a0s), or start and stop "
                    f"recording closer to the motion.",
                    episodes=list(runs),
                )
            )
        return findings

    def _tolerance(self, dataset: DoctorDataset, config: DoctorConfig) -> FloatArray:
        stacked = [motion for e in dataset.episodes if (motion := _motion(e)) is not None and len(motion)]
        width = stacked[0].shape[1] if stacked else 0
        if is_so101(dataset.robot_type):
            return np.full(width, config.idle.tolerance_deg)
        values = np.concatenate(stacked) if stacked else np.zeros((0, width))
        span = np.percentile(values, 99, axis=0) - np.percentile(values, 1, axis=0) if len(values) else 0
        return np.maximum(np.asarray(span, np.float64) * config.idle.relative_tolerance, 1e-9)

    def _unit(self, dataset: DoctorDataset, config: DoctorConfig) -> str:
        if is_so101(dataset.robot_type):
            return f"{number(config.idle.tolerance_deg)}° (gripper: percentage points)"
        return f"{number(config.idle.relative_tolerance * 100)}% of each joint's range"


def _motion(episode: EpisodeData) -> FloatArray | None:
    """State and action side by side, `(frames, state + action components)`; whichever exists."""
    parts = [array for name in (STATE, ACTION) if (array := episode.get(name)) is not None]
    if not parts or len({len(part) for part in parts}) != 1:
        return None
    return np.concatenate(parts, axis=1)
