# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D15 · Frozen frames: a camera that stalls, or delivers fewer frames than the dataset claims.

A recording loop that reads a camera which has not produced a new frame stores the previous one again. The
policy then sees a still picture while the arm moves: the image and the joint positions disagree. A still
picture by itself is normal (a still scene in a simulator renders the same pixels twice), so the doctor only
calls a frame *frozen* when nothing in it changed although the arm moved. It reports:

- **stalls**: a run of repeated frames during which the arm travelled a clear distance;
- **repeated frames**: many single copies while the arm moves, the sign of a camera running slower than the
  dataset's fps (for example 15 fps in a 30 fps dataset repeats every other frame).

A camera whose picture rarely changes while the arm moves does not see the arm, so its copies cannot be told
from a still scene; it is left out with a note.
"""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._components import Layout, component_span, layout
from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.checks._video import camera_label, tracks, video_skip_reason
from benchtop_data.config import DoctorConfig, FrozenConfig
from benchtop_data.dataset import STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["FrozenCheck", "copy_runs"]

type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]

_MIN_FRAMES: Final = 2
_MIN_MOVING: Final = 30  # moving frames a camera needs before judging whether it sees the arm


def copy_runs(copies: BoolArray) -> list[tuple[int, int]]:
    """Runs of consecutive true values as `(first, stop)` frame ranges (`stop` excluded)."""
    padded = np.concatenate([[False], copies.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return [(int(edges[k]), int(edges[k + 1])) for k in range(0, len(edges), 2)]


@dataclass(frozen=True, slots=True)
class _Episode:
    index: int
    moving: int  # frames in which the arm moved
    copies_while_moving: int
    stall: tuple[int, int] | None  # longest stall, (first frame, frames)


class FrozenCheck(Check):
    """D15: every frame is a new picture while the arm moves."""

    id = "D15"
    title = "Frozen frames"
    catches = "A camera that stalls, or repeats frames because it runs slower than the dataset's fps"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        reason = video_skip_reason(dataset)
        if reason is not None:
            return reason
        if not dataset.has(STATE) or layout(dataset, STATE) is None:
            return f"telling a frozen camera from a still arm needs {STATE} (see D1)"
        components = layout(dataset, STATE)
        if components is not None and not components.arm:
            return f"{STATE} has no arm joints"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        components = layout(dataset, STATE)
        if components is None:  # pragma: no cover - skip_reason rules this out
            return []
        named = [k for k in components.arm if components.names[k] in config.frozen.joints]
        joints = tuple(named) or components.arm
        speed_limit, travel_limit = self._limits(dataset, components, joints, config.frozen)
        findings: list[Finding] = []
        for camera in dataset.camera_names:
            measured = tracks(dataset, camera)
            results: list[_Episode] = []
            responsive = moving_total = 0
            for episode, track in measured:
                state = episode.get(STATE)
                if state is None or len(state) != track.n_frames or track.n_frames < _MIN_FRAMES:
                    continue
                arm = state[:, list(joints)]
                step = np.abs(np.diff(arm, axis=0)) / speed_limit
                moving = np.concatenate([[False], np.nanmax(step, axis=1) >= 1.0])
                copies = np.concatenate([[False], track.change[1:] <= config.frozen.max_change])
                responsive += int(np.sum(moving & ~copies))
                moving_total += int(np.sum(moving))
                results.append(
                    _Episode(
                        index=episode.index,
                        moving=int(moving.sum()),
                        copies_while_moving=int(np.sum(moving & copies)),
                        stall=self._stall(arm, copies, travel_limit, config.frozen.min_run_frames),
                    )
                )
            if moving_total < _MIN_MOVING:
                continue
            label = camera_label(camera)
            if responsive / moving_total < config.frozen.min_response:
                findings.append(self._blind(label, responsive / moving_total, config.frozen))
                continue
            findings.extend(self._findings(dataset, label, results, config.frozen))
        return findings

    def _limits(
        self, dataset: DoctorDataset, components: Layout, joints: tuple[int, ...], settings: FrozenConfig
    ) -> tuple[FloatArray, FloatArray]:
        """Per joint: the step that counts as moving, and the travel that makes copies a stall."""
        count = len(joints)
        if components.so101:
            return np.full(count, settings.min_speed_deg), np.full(count, settings.min_travel_deg)
        spans = component_span(dataset, STATE, joints)
        spans = np.where(spans > 0, spans, np.inf)  # a joint that never moves never counts as moving
        return spans * settings.relative_speed, spans * settings.relative_travel

    def _stall(
        self, arm: FloatArray, copies: BoolArray, travel_limit: FloatArray, min_run: int
    ) -> tuple[int, int] | None:
        """The longest run of at least `min_run` copies during which some joint travelled `travel_limit`."""
        longest: tuple[int, int] | None = None
        for first, stop in copy_runs(copies):
            if stop - first < min_run:
                continue
            shown = arm[first - 1 : stop]  # the picture of frame first − 1 is shown until stop − 1
            travel = (np.nanmax(shown, axis=0) - np.nanmin(shown, axis=0)) / travel_limit
            if np.nanmax(travel) >= 1.0 and (longest is None or stop - first > longest[1]):
                longest = (first, stop - first)
        return longest

    def _blind(self, label: str, response: float, settings: FrozenConfig) -> Finding:
        return self.finding(
            Severity.INFO,
            f"The {label} camera does not seem to see the arm",
            detail=f"The {label} camera's picture changes in only {number(response * 100, 0)}% of the frames "
            f"in which the arm moves (at least {number(settings.min_response * 100, 0)}% are needed), so a "
            "stalled frame cannot be told from a still scene; frozen frames were not looked for.",
            fix="nothing to do if the camera films only part of the workspace; otherwise check that it "
            "records at all (look at a few frames of its video).",
        )

    def _findings(
        self, dataset: DoctorDataset, label: str, results: list[_Episode], settings: FrozenConfig
    ) -> list[Finding]:
        findings = []
        stalled: dict[int, tuple[int, int]] = {r.index: r.stall for r in results if r.stall is not None}
        if stalled:
            worst = max(stalled, key=lambda index: stalled[index][1])
            first, frames = stalled[worst]
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera stalls",
                    detail=f"In {episode_list(list(stalled))} the {label} picture stands still for at least "
                    f"{plural(settings.min_run_frames, 'frame')} while the arm moves on (the longest: "
                    "episode "
                    f"{worst}, {plural(frames, 'frame')} = {number(frames / dataset.fps, 2)} s from frame "
                    f"{first}). The policy is shown an old picture with new joint positions.",
                    fix="check the camera's USB bandwidth (one camera per USB controller, or a lower "
                    "resolution) and the recording computer's load, then re-record these episodes.",
                    episodes=list(stalled),
                )
            )
        repeating = {
            r.index: r.copies_while_moving / r.moving
            for r in results
            if r.index not in stalled
            and r.moving
            and r.copies_while_moving / r.moving > settings.max_fraction
        }
        if repeating:
            share = float(np.median(list(repeating.values())))
            effective = dataset.fps * (1.0 - share)
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera repeats frames",
                    detail=f"In {episode_list(list(repeating))} more than "
                    f"{number(settings.max_fraction * 100, 0)}% of the {label} frames taken while the arm "
                    f"moves are copies of the previous one (median {number(share * 100, 0)}%): the camera "
                    f"delivers about {number(effective, 0)} new frames per second, not "
                    f"{number(dataset.fps, 0)}.",
                    fix=f"set the camera to at least {number(dataset.fps, 0)} fps (some webcams halve their "
                    "rate in low light or at high resolution), or record the dataset at the camera's rate.",
                    episodes=list(repeating),
                )
            )
        return findings
