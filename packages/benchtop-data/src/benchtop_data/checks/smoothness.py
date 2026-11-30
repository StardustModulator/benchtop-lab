# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D7 · Action smoothness: spikes, jumps and jitter in the commanded arm motion (teleoperation glitches).

Two measures, both on the arm joints of the action (the gripper's open/close steps are D8's business):

- **Spikes and jumps.** The *midpoint residual* of a frame is how far its value sits from the midpoint of its
  two neighbours. A smooth motion keeps it tiny (half the change in velocity per frame); a one-frame spike of
  height h gives h, a sudden jump h/2. A residual both large in absolute terms and far outside the dataset's
  own spread of residuals is a glitch.
- **Jitter.** The *jitter index* of an episode compares the frame-to-frame noise in its commanded motion,
  estimated robustly from the third differences (jerk), with its mean squared velocity. White noise gives 1
  and a smooth motion close to 0, whatever the units. Episodes far jerkier than the rest are flagged as well.
"""

import math
from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._components import Layout, component_span, layout, layout_skip_reason
from benchtop_data.checks._text import delete_command, episode_list, number, plural
from benchtop_data.config import DoctorConfig, SmoothnessConfig
from benchtop_data.dataset import ACTION, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["SmoothnessCheck", "jitter_index", "midpoint_residual"]

type FloatArray = npt.NDArray[np.float64]

_NOISE_RATIO: Final = 10.0  # mean(Δ³x²) / mean(Δx²) for white noise
_MAD_TO_SIGMA: Final = 1.4826
_MIN_FRAMES: Final = 4


def midpoint_residual(values: FloatArray) -> FloatArray:
    """How far each inner frame sits from the midpoint of its neighbours, `(frames − 2, components)`."""
    return np.asarray(values[1:-1] - (values[:-2] + values[2:]) / 2, np.float64)


def jitter_index(values: FloatArray, min_noise: float = 0.0) -> float | None:
    """Share of an episode's commanded motion that is frame-to-frame noise: 0 smooth, 1 pure noise.

    The noise of each component is estimated robustly from its third differences (scaled median absolute
    deviation, which a smooth motion barely changes and a few isolated glitches do not move), and compared
    with the mean squared velocity: `sqrt(Σ noise²(Δ³a) / (10 · Σ mean(Δa²)))`. White noise gives 1.

    Args:
        values: `(frames, components)` positions in comparable units.
        min_noise: A component whose noise (standard deviation of its positions) is below this counts as
            noise-free, so encoder quantisation and one-step flicker on a mostly still arm are not jitter.

    Returns:
        The index, or `None` when the episode is too short or does not move.
    """
    if len(values) < _MIN_FRAMES:
        return None
    velocity = float(np.sum(np.mean(np.diff(values, axis=0) ** 2, axis=0)))
    if velocity <= 0:
        return None
    jerk = np.diff(values, n=3, axis=0)
    spread = _MAD_TO_SIGMA * np.median(np.abs(jerk - np.median(jerk, axis=0)), axis=0)
    # Δ³ of white noise spreads √20 times as much as the noise itself
    spread[spread < min_noise * math.sqrt(2 * _NOISE_RATIO)] = 0.0
    return math.sqrt(float(np.sum(spread**2)) / (_NOISE_RATIO * velocity))


@dataclass(frozen=True, slots=True)
class _Spike:
    episode: int
    frame: int
    component: int
    size: float  # in the recorded units


class SmoothnessCheck(Check):
    """D7: the commanded arm motion is smooth, without one-frame spikes, jumps or jitter."""

    id = "D7"
    title = "Action smoothness"
    catches = "Spikes, jumps and jitter in the commanded arm motion (teleoperation glitches)"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        reason = layout_skip_reason(dataset, ACTION)
        if reason is not None:
            return reason
        components = layout(dataset, ACTION)
        if components is not None and not components.arm:
            return f"{ACTION} has no arm joints, only a gripper (see D8)"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.smoothness
        components = layout(dataset, ACTION)
        if components is None:  # pragma: no cover - skip_reason rules this out
            return []
        columns = list(components.arm)
        if components.so101:
            scale: FloatArray = np.ones(len(columns))
        else:
            spans = component_span(dataset, ACTION, tuple(columns))
            columns = [column for column, span in zip(columns, spans.tolist(), strict=True) if span > 0]
            scale = 1.0 / spans[spans > 0]
        if not columns:
            return []
        actions = {
            episode.index: array[:, columns] * scale
            for episode in dataset.episodes
            if (array := episode.get(ACTION)) is not None
            and len(array) >= _MIN_FRAMES
            and np.isfinite(array[:, columns]).all()
        }
        findings = []
        spikes = self._spikes(actions, settings, components.so101)
        if spikes:
            findings.append(self._spike_finding(dataset, spikes, components, columns, scale))
        findings += self._jitter(dataset, actions, settings, components)
        return findings

    def _spikes(
        self, actions: dict[int, FloatArray], settings: SmoothnessConfig, so101: bool
    ) -> list[_Spike]:
        residuals = {index: midpoint_residual(values) for index, values in actions.items()}
        if not residuals:
            return []
        pooled = np.concatenate(list(residuals.values()))
        if not len(pooled):
            return []
        center = np.median(pooled, axis=0)
        sigma = _MAD_TO_SIGMA * np.median(np.abs(pooled - center), axis=0)
        limit = settings.spike_deg if so101 else settings.spike_relative
        threshold = np.maximum(limit, settings.spike_robust_z * sigma)
        found = []
        for index, residual in residuals.items():
            flagged = np.abs(residual) >= threshold
            frames = np.flatnonzero(flagged.any(axis=1))
            # a jump flags the frames on both sides of it, and one glitch may hit several joints at once:
            # adjacent flagged frames, on any joints, are one glitch
            events = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1) if len(frames) else []
            for event in events:
                sizes = np.where(flagged[event], np.abs(residual[event]), 0.0)
                row, component = np.unravel_index(int(np.argmax(sizes)), sizes.shape)
                found.append(_Spike(index, int(event[row]) + 1, int(component), float(sizes[row, component])))
        return found

    def _spike_finding(
        self,
        dataset: DoctorDataset,
        spikes: list[_Spike],
        components: Layout,
        columns: list[int],
        scale: FloatArray,
    ) -> Finding:
        largest = max(spikes, key=lambda spike: spike.size)
        size = largest.size / float(scale[largest.component])
        unit = "°" if components.so101 else ""
        joint = components.names[columns[largest.component]]
        episodes = sorted({spike.episode for spike in spikes})
        return self.finding(
            Severity.WARNING,
            "Spikes or jumps in the action",
            detail=f"{plural(len(spikes), 'one-frame spike or jump', 'one-frame spikes or jumps')} in "
            f"{episode_list(episodes)}. The largest puts {joint} {number(size, 1)}{unit} off the midpoint of "
            f"its neighbours (episode {largest.episode}, frame {largest.frame}): a one-frame spike of that "
            "size, or a jump of twice that. Smooth teleoperation never changes this much in one frame, so "
            "these are glitches a policy would imitate.",
            fix="look for a bad leader-arm reading (a loose cable, a joint wrapping around ±180°) or dropped "
            "teleoperation messages, fix it before recording more, and delete or repair the episodes: "
            f"{delete_command(dataset.repo_id, dataset.path, episodes)}",
            episodes=episodes,
        )

    def _jitter(
        self,
        dataset: DoctorDataset,
        actions: dict[int, FloatArray],
        settings: SmoothnessConfig,
        components: Layout,
    ) -> list[Finding]:
        motion = settings.min_motion_deg if components.so101 else settings.relative_motion
        floor = settings.min_noise_deg if components.so101 else settings.relative_min_noise
        indices = {
            i: value
            for i, values in actions.items()
            if np.any(np.ptp(values, axis=0) >= motion) and (value := jitter_index(values, floor)) is not None
        }
        findings = []
        jittery = {i: value for i, value in indices.items() if value > settings.max_jitter}
        if jittery:
            values = np.asarray(list(jittery.values()))
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Jittery actions",
                    detail=f"Frame-to-frame noise dominates the commanded arm motion in "
                    f"{episode_list(list(jittery))}: jitter index {number(float(np.median(values)))} "
                    f"(median; highest {number(float(values.max()))}), above the limit of "
                    f"{number(settings.max_jitter)} (0 is a smooth motion, 1 pure noise).",
                    fix="steady the teleoperation (a firmer hold, a low-pass filter on the leader readings) "
                    "and check the leader arm for a loose joint; a policy trained on jitter reproduces it.",
                    episodes=list(jittery),
                )
            )
        rest = {
            i: value
            for i, value in indices.items()
            if i not in jittery and value >= settings.min_outlier_jitter
        }
        if len(indices) < settings.min_episodes or not rest:
            return findings
        # indices below a tenth of min_outlier_jitter (noise under the floor gives 0) count as that tenth
        smooth = settings.min_outlier_jitter / 10
        logs = np.log(np.maximum(np.asarray(list(indices.values())), smooth))
        median = float(np.median(logs))
        mad = _MAD_TO_SIGMA * float(np.median(np.abs(logs - median)))
        outliers = {
            i: value
            for i, value in rest.items()
            if math.log(value) - median >= math.log(settings.min_ratio)
            and (mad == 0 or (math.log(value) - median) / mad > settings.robust_z)
        }
        if outliers:
            typical = float(np.median(list(indices.values())))
            highest = max(outliers.values())
            others = (
                f"a median of {number(typical, 3)} ({number(highest / typical, 1)} times)"
                if typical >= smooth
                else f"a median below {number(smooth, 3)} (the others are smooth)"
            )
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Episodes jerkier than the rest",
                    detail=f"{episode_list(list(outliers))} {'is' if len(outliers) == 1 else 'are'} much "
                    f"jerkier than the others: jitter index up to {number(highest, 3)} against {others}.",
                    fix="watch these episodes' videos: a hurried or shaky take, or a different operator; "
                    "re-record or delete them so the demonstrations agree.",
                    episodes=list(outliers),
                )
            )
        return findings
