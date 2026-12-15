# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D2 · FPS and timestamps: the metadata frame rate matches the timestamps, which step evenly without gaps."""

import math
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.so101 import is_so101

__all__ = ["TimingCheck"]

type FloatArray = npt.NDArray[np.float64]

_SAME_INSTANT_S: Final = 1e-6
_BENCHTOP_FPS: Final = 30
_MIN_STEPS_FOR_JITTER: Final = 2
_UNITS: Final = (("milliseconds", 1e3), ("microseconds", 1e6), ("nanoseconds", 1e9))


class TimingCheck(Check):
    """D2: one frame every `1/fps` seconds, starting at 0, in order, without duplicates, gaps or jitter."""

    id = "D2"
    title = "FPS and timestamps"
    catches = "Metadata fps mismatch, gaps, jitter, duplicate or backwards timestamps"
    weight = 15

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        if not dataset.episodes:
            return "the dataset has no episodes (see D1)"
        if any(e.timestamp is None or e.frame_index is None for e in dataset.episodes):
            return "the dataset has no timestamp or frame_index column (see D1)"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        if not (math.isfinite(dataset.fps) and dataset.fps > 0):
            return [
                self.finding(
                    Severity.ERROR,
                    f"The metadata frame rate is {number(dataset.fps)}\u00a0fps",
                    detail="meta/info.json must give a positive fps; LeRobot uses it to step through frames.",
                    fix='set "fps" in meta/info.json to the recording rate (30 for Benchtop Lab).',
                )
            ]
        findings = [*self._frame_indices(dataset), *self._order(dataset)]
        rate = self._rate(dataset, config)
        findings += rate
        if not rate:  # a wrong fps makes every step a gap or jitter: report the cause once
            findings += self._gaps_and_jitter(dataset, config)
        findings += self._start(dataset, config)
        if is_so101(dataset.robot_type) and dataset.fps != _BENCHTOP_FPS:
            findings.append(
                self.finding(
                    Severity.INFO,
                    f"Recorded at {number(dataset.fps)}\u00a0fps",
                    detail="Benchtop Lab's simulator and reference policies run at "
                    f"{_BENCHTOP_FPS}\u00a0fps.",
                    fix="nothing to do, but resample to "
                    f"{_BENCHTOP_FPS}\u00a0fps before mixing with sim data.",
                )
            )
        return findings

    def _frame_indices(self, dataset: DoctorDataset) -> list[Finding]:
        bad = [
            e.index
            for e in dataset.episodes
            if e.frame_index is not None and not np.array_equal(e.frame_index, np.arange(e.length))
        ]
        if not bad:
            return []
        return [
            self.finding(
                Severity.ERROR,
                "frame_index does not count 0, 1, 2, … within each episode",
                detail=f"Skipped, repeated or shuffled frame indices in {episode_list(bad)}.",
                fix="re-export the dataset with LeRobot's dataset tools; frames were dropped or reordered.",
                episodes=bad,
            )
        ]

    def _order(self, dataset: DoctorDataset) -> list[Finding]:
        duplicates, backwards = [], []
        for episode in dataset.episodes:
            steps = np.diff(_timestamps(episode.timestamp))
            if (np.abs(steps) <= _SAME_INSTANT_S).any():
                duplicates.append(episode.index)
            if (steps < -_SAME_INSTANT_S).any():
                backwards.append(episode.index)
        findings = []
        if duplicates:
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "Duplicate timestamps",
                    detail=f"Two frames share a timestamp in {episode_list(duplicates)}; video frames are "
                    "looked up by timestamp, so one of them is decoded twice.",
                    fix="drop the repeated frames (a camera or teleop loop that ran twice) and re-export.",
                    episodes=duplicates,
                )
            )
        if backwards:
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "Timestamps go backwards",
                    detail=f"A frame is earlier than the one before it in {episode_list(backwards)}.",
                    fix="sort the frames by time, or re-record: the recording clock was reset mid-episode.",
                    episodes=backwards,
                )
            )
        return findings

    def _rate(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        steps = np.concatenate([np.diff(_timestamps(e.timestamp)) for e in dataset.episodes])
        steps = steps[np.isfinite(steps) & (steps > _SAME_INSTANT_S)]
        if steps.size == 0:
            return []
        measured = 1.0 / float(np.median(steps))
        tolerance = config.timing.fps_tolerance
        if abs(measured / dataset.fps - 1.0) <= tolerance:
            return []
        unit = next(
            (name for name, scale in _UNITS if abs(measured * scale / dataset.fps - 1.0) <= tolerance), None
        )
        if unit is not None:
            factor = dict(_UNITS)[unit]
            fix = (
                f"the timestamps look like {unit}: divide them by {factor:,.0f} to get seconds and re-export."
            )
        else:
            fix = (
                f"set fps in meta/info.json to {round(measured)} if that is the true rate; otherwise fix the "
                "converter or recorder that wrote the timestamps (LeRobot writes frame_index / fps)."
            )
        return [
            self.finding(
                Severity.ERROR,
                f"Metadata says {number(dataset.fps)}\u00a0fps, timestamps advance at "
                f"{number(measured, _rate_digits(measured))}\u00a0fps",
                detail="The typical step between frames is "
                f"{number(1000 / measured, 1)}\u00a0ms instead of "
                f"{number(1000 / dataset.fps, 1)}\u00a0ms, so a policy "
                "trained on it acts at the wrong speed and video frames are matched to the wrong states.",
                fix=fix,
            )
        ]

    def _gaps_and_jitter(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        period = 1.0 / dataset.fps
        gappy: list[int] = []
        jittery: list[int] = []
        gaps, largest, worst_jitter = 0, 0.0, 0.0
        for episode in dataset.episodes:
            steps = np.diff(_timestamps(episode.timestamp))
            steps = steps[np.isfinite(steps) & (steps > _SAME_INSTANT_S)]
            long = steps > config.timing.gap_factor * period
            if long.any():
                gappy.append(episode.index)
                gaps += int(long.sum())
                largest = max(largest, float(steps.max()))
            regular = steps[~long]
            if regular.size >= _MIN_STEPS_FOR_JITTER:
                jitter = float(np.std(regular)) / period
                if jitter > config.timing.jitter_tolerance:
                    jittery.append(episode.index)
                    worst_jitter = max(worst_jitter, jitter)
        findings = []
        if gappy:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Gaps between frames (dropped frames)",
                    detail=f"{plural(gaps, 'step')} longer than {number(config.timing.gap_factor)} frame "
                    f"periods in {episode_list(gappy)}; the largest is {number(largest * 1000, 1)}\u00a0ms "
                    f"(expected {number(period * 1000, 1)}\u00a0ms).",
                    fix="lerobot-record writes timestamps as frame_index / fps, so gaps come from a "
                    "converter or a custom recorder: fix its timestamps, or drop the affected episodes.",
                    episodes=gappy,
                )
            )
        if jittery:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Uneven frame timing (jitter)",
                    detail=f"The frame period varies by up to {number(worst_jitter * 100, 1)}% (standard "
                    f"deviation; tolerance {number(config.timing.jitter_tolerance * 100, 1)}%) in "
                    f"{episode_list(jittery)}.",
                    fix="check the converter or recorder that wrote these timestamps (lerobot-record "
                    "writes frame_index / fps); timing problems while recording show as frozen frames (D15).",
                    episodes=jittery,
                )
            )
        return findings

    def _start(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        late = [
            e.index
            for e in dataset.episodes
            if e.length and abs(float(_timestamps(e.timestamp)[0])) > config.timing.start_tolerance_s
        ]
        if not late:
            return []
        return [
            self.finding(
                Severity.WARNING,
                "Episodes do not start at timestamp 0",
                detail=f"The first timestamp is not 0 in {episode_list(late)}; LeRobot measures time from "
                "each episode's start, so video frames may be looked up at the wrong time.",
                fix="subtract each episode's first timestamp, or re-export with LeRobot's dataset tools.",
                episodes=late,
            )
        ]


def _timestamps(values: FloatArray | None) -> FloatArray:
    return np.zeros(0) if values is None else values


def _rate_digits(rate: float) -> int:
    """Decimals that show a rate to two significant figures (at least one), so 0.03 fps never reads 0."""
    return max(1, 1 - math.floor(math.log10(rate))) if rate > 0 else 1
