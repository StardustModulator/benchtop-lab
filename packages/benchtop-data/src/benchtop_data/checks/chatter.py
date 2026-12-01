# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D8 · Gripper chatter: the gripper opening and closing again and again within a moment.

A pick closes the gripper once and a place opens it once; a regrasp adds a swing or two. Chatter is many
swings in quick succession, usually a worn or half-pressed teleoperation trigger. Swings are found with a
*zigzag* filter: a turning point is confirmed once the opening has moved back from it by at least a minimum
swing, so sensor noise and the small wobble of a stalled grip never count. Too many swings within a short
window is chatter. The commanded gripper (action) is checked first; the measured one (state) is reported on
its own only where the command is calm, since a chattering command makes the state chatter too.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._components import component_span, layout, layout_skip_reason
from benchtop_data.checks._text import delete_command, episode_list, number
from benchtop_data.config import ChatterConfig, DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["ChatterCheck", "densest_swings", "turning_points"]

type FloatArray = npt.NDArray[np.float64]

_MIN_FRAMES: Final = 2


def turning_points(values: FloatArray, swing: float) -> list[int]:
    """Frames of the confirmed turning points of a signal (a zigzag filter).

    Args:
        values: 1-D signal, e.g. the gripper opening per frame; non-finite values are ignored.
        swing: A turning point is confirmed once the signal has moved back from it by at least this much.

    Returns:
        Frame indices of the turning points in order, starting with the point the first swing starts from and
        ending with the extreme of the last swing; empty when the signal never moves by `swing`.
    """
    frames = np.flatnonzero(np.isfinite(values))
    if len(frames) < _MIN_FRAMES:
        return []
    x = values[frames]
    points: list[int] = []
    high = low = 0
    trend = 0
    extreme = 0
    for i in range(1, len(x)):
        if trend == 0:
            high = i if x[i] > x[high] else high
            low = i if x[i] < x[low] else low
            if x[high] - x[low] >= swing:
                start, extreme, trend = (low, high, 1) if low < high else (high, low, -1)
                points.append(start)
        elif trend == 1:
            if x[i] > x[extreme]:
                extreme = i
            elif x[extreme] - x[i] >= swing:
                points.append(extreme)
                extreme, trend = i, -1
        elif x[i] < x[extreme]:
            extreme = i
        elif x[i] - x[extreme] >= swing:
            points.append(extreme)
            extreme, trend = i, 1
    if trend != 0:
        points.append(extreme)
    return [int(frames[point]) for point in points]


@dataclass(frozen=True, slots=True)
class _Burst:
    swings: int
    start: int  # frame
    stop: int  # frame


def densest_swings(points: Sequence[int], window: float) -> tuple[int, int, int]:
    """The most swings that fit within `window` frames.

    Args:
        points: Turning-point frames, as returned by `turning_points`.
        window: Window length in frames.

    Returns:
        `(swings, first frame, last frame)` of the densest burst; `(0, 0, 0)` without any swing.
    """
    best = (0, 0, 0)
    stop = 0
    for start in range(len(points)):
        stop = max(stop, start)
        while stop + 1 < len(points) and points[stop + 1] - points[start] <= window:
            stop += 1
        if stop - start > best[0]:
            best = (stop - start, points[start], points[stop])
    return best


class ChatterCheck(Check):
    """D8: the gripper does not open and close again and again within a moment."""

    id = "D8"
    title = "Gripper chatter"
    catches = "Rapid open/close oscillation of the gripper (a bouncing teleoperation trigger)"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        reason = layout_skip_reason(dataset, ACTION)
        if reason is not None:
            return reason
        components = layout(dataset, ACTION)
        if components is not None and components.gripper is None:
            return f"{ACTION} has no gripper component (SO-101 gripper.pos, or a name containing 'gripper')"
        if not (np.isfinite(dataset.fps) and dataset.fps > 0):
            return "the metadata frame rate is not a positive number (see D2)"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.chatter
        components = layout(dataset, ACTION)
        if components is None or components.gripper is None:  # pragma: no cover - see skip_reason
            return []
        gripper = components.gripper
        findings = []
        commanded = self._bursts(dataset, ACTION, gripper, settings, components.so101)
        if commanded:
            findings.append(self._finding(dataset, ACTION, commanded, settings, components.so101))
        same_layout = layout(dataset, STATE, ACTION) is not None and dataset.has(STATE)
        if same_layout:
            measured = {
                index: burst
                for index, burst in self._bursts(dataset, STATE, gripper, settings, components.so101).items()
                if index not in commanded
            }
            if measured:
                findings.append(self._finding(dataset, STATE, measured, settings, components.so101))
        return findings

    def _bursts(
        self, dataset: DoctorDataset, feature: str, gripper: int, settings: ChatterConfig, so101: bool
    ) -> dict[int, _Burst]:
        if so101:
            swing = settings.min_swing_percent
        else:
            span = float(component_span(dataset, feature, (gripper,))[0])
            if span <= 0:
                return {}
            swing = settings.relative_swing * span
        window = settings.window_s * dataset.fps
        bursts = {}
        for episode in dataset.episodes:
            values = episode.get(feature)
            if values is None:
                continue
            swings, start, stop = densest_swings(turning_points(values[:, gripper], swing), window)
            if swings >= settings.min_swings:
                bursts[episode.index] = _Burst(swings, start, stop)
        return bursts

    def _finding(
        self,
        dataset: DoctorDataset,
        feature: str,
        bursts: dict[int, _Burst],
        settings: ChatterConfig,
        so101: bool,
    ) -> Finding:
        worst_index, worst = max(bursts.items(), key=lambda item: (item[1].swings, -item[0]))
        size = (
            f"{number(settings.min_swing_percent)} points"
            if so101
            else (f"{number(settings.relative_swing * 100)}% of its range")
        )
        seconds = (worst.stop - worst.start) / dataset.fps
        if feature == ACTION:
            title = "Gripper chatter in the action"
            what = "The gripper command swings (opens or closes)"
            fix = (
                "the gripper control is bouncing (a worn or half-pressed trigger, or a leader gripper "
                "resting near the point where it switches); hold it firmly or add hysteresis, and trim or "
                f"delete the affected episodes, since a policy copies the chatter: "
                f"{delete_command(dataset.repo_id, dataset.path, list(bursts))}"
            )
        else:
            title = "Gripper chatter in the state"
            what = "The measured gripper swings (opens or closes), although its command is calm,"
            fix = (
                "the gripper is oscillating by itself: check its horn and screws for play, and that the "
                "object is not slipping in and out of the grasp; recalibrate the gripper if it keeps hunting."
            )
        return self.finding(
            Severity.WARNING,
            title,
            detail=f"{what} at least {settings.min_swings} times within {number(settings.window_s)}\u00a0s "
            f"(by {size} or more each time) in {episode_list(list(bursts))}. The worst is episode "
            f"{worst_index}: {worst.swings} swings in {number(seconds, 1)}\u00a0s from frame {worst.start}.",
            fix=fix,
            episodes=list(bursts),
        )
