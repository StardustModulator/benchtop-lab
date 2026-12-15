# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D6 · Action–state lag: the measured joints should follow the commanded ones a few frames later.

Under position control the state moves like the action, delayed by the controller (one to three frames for an
SO-101 at 30 fps). The delay is found per episode as the shift that best lines up the commanded and measured
joint *velocities* (frame-to-frame differences, which carry the timing much more sharply than positions). A
delay much longer than the controller's, a negative one (the arm moving before it is told to), or no match at
all means the columns are misaligned, usually by a conversion or a merge, and a policy would learn commands
that arrive at the wrong time.
"""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._components import Layout, component_span, layout, layout_skip_reason
from benchtop_data.checks._text import delete_command, episode_list, number
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["LagCheck", "LagEstimate", "estimate_lag"]

type FloatArray = npt.NDArray[np.float64]

_MIN_FRAMES: Final = 8
_LEAD_FRAMES: Final = 0.75
_SMOOTHING: Final = 3


@dataclass(frozen=True, slots=True)
class LagEstimate:
    """How far the state trails the action in one episode.

    Attributes:
        frames: The best whole-frame delay; positive when the state follows the action.
        refined: The delay refined between frames (parabolic fit around the peak), for reporting.
        correlation: Correlation of commanded and measured velocities at that delay (1 is a perfect match).
        at_edge: Whether the best delay is the largest one tried, so the true delay may be longer still.
    """

    frames: int
    refined: float
    correlation: float
    at_edge: bool


def estimate_lag(action: FloatArray, state: FloatArray, *, search: int) -> LagEstimate | None:
    """Find the delay at which the state's velocity best matches the action's.

    Args:
        action: Commanded positions, `(frames, components)`, already scaled to comparable units.
        state: Measured positions, same shape.
        search: Delays from `-search` to `+search` frames are tried (fewer for short episodes).

    Returns:
        The estimate, or `None` when the episode is too short, has non-finite values, or its command does not
        move. A state that never changes while the command moves gives a correlation of 0.
    """
    if action.shape != state.shape or len(action) < _MIN_FRAMES:
        return None
    if not (np.isfinite(action).all() and np.isfinite(state).all()):
        return None  # D1 reports non-finite values
    commanded = np.diff(action, axis=0)
    measured = np.diff(state, axis=0)
    if not np.any(commanded):
        return None
    if not np.any(measured):  # the arm is told to move and the reading never changes: a frozen state
        return LagEstimate(frames=0, refined=0.0, correlation=0.0, at_edge=False)
    # a short symmetric smoothing of both sides damps sensor noise without moving the peak
    commanded, measured = _smooth(commanded), _smooth(measured)
    steps = len(commanded)
    search = min(search, steps // 2)
    lags = np.arange(-search, search + 1)
    scores = np.zeros(len(lags))
    for position, lag in enumerate(lags.tolist()):
        a = commanded[: steps - lag] if lag >= 0 else commanded[-lag:]
        s = measured[lag:] if lag >= 0 else measured[: steps + lag]
        energy = float(np.sqrt(np.sum(a * a) * np.sum(s * s)))
        scores[position] = float(np.sum(a * s)) / energy if energy > 0 else 0.0
    best = int(np.argmax(scores))
    refined = float(lags[best])
    if 0 < best < len(lags) - 1:
        before, peak, after = scores[best - 1 : best + 2]
        curvature = before - 2 * peak + after
        if curvature < 0:
            refined += float(np.clip(0.5 * (before - after) / curvature, -0.5, 0.5))
    return LagEstimate(
        frames=int(lags[best]),
        refined=refined,
        correlation=float(scores[best]),
        at_edge=best in {0, len(lags) - 1},
    )


def _smooth(velocity: FloatArray) -> FloatArray:
    kernel = np.ones(_SMOOTHING) / _SMOOTHING
    return np.stack([np.convolve(column, kernel, mode="valid") for column in velocity.T], axis=1)


class LagCheck(Check):
    """D6: the state follows the action by a few frames, as a position-controlled arm does."""

    id = "D6"
    title = "Action–state lag"
    catches = (
        "Action and state misaligned in time: the state lags by too many frames, leads, or does not follow"
    )
    weight = 15

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        return layout_skip_reason(dataset, STATE, ACTION)

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.lag
        components = layout(dataset, STATE, ACTION)
        if components is None:  # pragma: no cover - skip_reason rules this out
            return []
        columns, scale, motion = self._units(dataset, config, components)
        if not columns:
            return []
        estimates: dict[int, LagEstimate] = {}
        unmatched: dict[int, float] = {}
        for episode in dataset.episodes:
            action, state = episode.get(ACTION), episode.get(STATE)
            # An empty or one-frame episode has no lag to measure (D3 reports it).
            if action is None or state is None or len(action) != len(state) or len(action) < 2:  # noqa: PLR2004
                continue
            commanded = action[:, columns]
            if not np.isfinite(commanded).all():
                continue
            if not np.any(np.ptp(commanded, axis=0) >= motion):
                continue  # D4 reports episodes that never move
            estimate = estimate_lag(
                commanded * scale, state[:, columns] * scale, search=settings.search_frames
            )
            if estimate is None:
                continue
            if estimate.correlation < settings.min_correlation:
                unmatched[episode.index] = estimate.correlation
            else:
                estimates[episode.index] = estimate
        late = {i: e for i, e in estimates.items() if e.frames > settings.max_lag_frames}
        # noise can make a zero delay peak at −1 (refined to about −0.5); a real lead is about −1 or less
        early = {i: e for i, e in estimates.items() if e.refined <= -_LEAD_FRAMES}
        findings = []
        if late:
            findings.append(self._late(dataset, late, settings.max_lag_frames))
        if early:
            findings.append(self._early(dataset, early))
        if unmatched:
            findings.append(self._unmatched(dataset, unmatched, settings.min_correlation))
        return findings

    def _units(
        self, dataset: DoctorDataset, config: DoctorConfig, components: Layout
    ) -> tuple[list[int], FloatArray, FloatArray]:
        """Arm columns to compare, a scale per column, and the motion an episode needs per column."""
        columns = list(components.arm) or ([] if components.gripper is None else [components.gripper])
        if components.so101:
            return columns, np.ones(len(columns)), np.full(len(columns), config.lag.min_motion_deg)
        spans = component_span(dataset, ACTION, tuple(columns))
        moving = spans > 0
        kept = [column for column, keep in zip(columns, moving.tolist(), strict=True) if keep]
        spans = spans[moving]
        return kept, 1.0 / spans, spans * config.lag.relative_motion

    def _ms(self, dataset: DoctorDataset, frames: float) -> str:
        if dataset.fps <= 0:
            return ""
        return f" ({number(frames / dataset.fps * 1000, 0)}\u00a0ms)"

    def _late(self, dataset: DoctorDataset, late: dict[int, LagEstimate], limit: int) -> Finding:
        delays = np.asarray([estimate.refined for estimate in late.values()])
        longest = max(late.values(), key=lambda estimate: estimate.refined)
        floor = "at least " if longest.at_edge else ""
        return self.finding(
            Severity.WARNING,
            f"The state trails the action by more than {limit} frames",
            detail=f"In {episode_list(list(late))} the measured joints follow the commands "
            f"{number(float(np.median(delays)), 1)} frames{self._ms(dataset, float(np.median(delays)))} late "
            f"(median; the longest is {floor}{number(longest.refined, 1)} "
            f"frames). A position-controlled arm follows within 0 to {limit} frames"
            f"{self._ms(dataset, limit)}, so the columns are probably shifted against each other, and a "
            "policy would learn commands that take effect too late.",
            fix="if a conversion or merge shifted the action column, realign it with the state; if the arm "
            "really is this slow, check the follower's connection and its position gain before recording "
            "more.",
            episodes=list(late),
        )

    def _early(self, dataset: DoctorDataset, early: dict[int, LagEstimate]) -> Finding:
        lead = max(1, round(-float(np.median([estimate.refined for estimate in early.values()]))))
        return self.finding(
            Severity.WARNING,
            "The state moves before the action",
            detail=f"In {episode_list(list(early))} the measured joints move "
            f"{number(-float(np.median([e.refined for e in early.values()])), 1)} frames before the commands "
            "that should cause them (median). The arm cannot anticipate its commands, so the action column "
            "is recorded late against the state.",
            fix=f"shift the action column earlier by the lead (about {lead} "
            f"{'frame' if lead == 1 else 'frames'}: use the action of frame t + {lead} for frame t), or "
            "re-export the dataset from the original recording.",
            episodes=list(early),
        )

    def _unmatched(self, dataset: DoctorDataset, unmatched: dict[int, float], minimum: float) -> Finding:
        best = max(unmatched.values())
        return self.finding(
            Severity.WARNING,
            "The state does not follow the action",
            detail=f"In {episode_list(list(unmatched))} the commanded and measured joint velocities do not "
            f"match at any delay up to the search limit (best correlation {number(best)}, below "
            f"{number(minimum)}). The state may be frozen, or the state and action may come from different "
            "takes or arms.",
            fix="check that the follower's readings were recorded and that each episode's state and action "
            f"come from the same take; delete episodes that cannot be repaired: "
            f"{delete_command(dataset.repo_id, dataset.path, list(unmatched))}",
            episodes=list(unmatched),
        )
