# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D14 · Exposure and blur: lighting and camera settings that change what the policy sees.

From the per-frame measurements (`benchtop_data.vision`) the doctor looks for, per camera:

- **brightness shifts**: episodes much darker or brighter than most (lights, daylight or exposure changed);
- **too dark or overexposed**: half the picture crushed to black or clipped to white;
- **jumps and hunting**: the exposure stepping from one frame to the next, or swinging up and down (an
  auto-exposure that never settles). Exposure is measured as the median brightness ratio of each pixel to the
  previous frame, so an arm moving through the picture barely moves it;
- **blur**: frames much less sharp than the camera usually is (motion blur), or whole episodes out of focus.
  Sharpness is normalised by brightness, so a darker picture is not mistaken for a blurred one.

A camera on the arm (a wrist camera, `DoctorConfig.camera.arm_mounted`) sweeps across the scene, so its
brightness and sharpness follow what it looks at. For it jumps, hunting and blurred single frames are not
looked for, and brightness shifts and focus between episodes are notes (they may be the view, not the camera);
only clipping stays a warning.
"""

import math
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.checks._video import arm_mounted, camera_label, level, tracks, video_skip_reason
from benchtop_data.checks.chatter import densest_swings, turning_points
from benchtop_data.config import DoctorConfig, ExposureConfig
from benchtop_data.dataset import DoctorDataset, EpisodeData
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.vision import CameraTrack

__all__ = ["ExposureCheck", "relative_sharpness"]

type FloatArray = npt.NDArray[np.float64]
type Measured = list[tuple[EpisodeData, CameraTrack]]

_ON_ARM: Final = (
    " The camera rides on the arm, so this may be what it looked at rather than its exposure or focus: this "
    "is a note, compare a few frames before acting on it."
)


def relative_sharpness(track: CameraTrack) -> FloatArray:
    """Sharpness divided by the squared brightness: a contrast measure that exposure does not change."""
    return np.asarray(track.sharpness / np.maximum(track.brightness, 1.0) ** 2, np.float64)


class ExposureCheck(Check):
    """D14: steady exposure and sharp frames, episode after episode."""

    id = "D14"
    title = "Exposure and blur"
    catches = "Brightness shifts, auto-exposure hunting, too dark or overexposed frames, motion blur"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        return video_skip_reason(dataset)

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        findings: list[Finding] = []
        for camera in dataset.camera_names:
            measured = tracks(dataset, camera)
            if not measured:
                continue
            label = camera_label(camera)
            settings = config.exposure
            on_arm = arm_mounted(camera, config.camera)
            findings.extend(self._brightness(measured, label, settings, on_arm=on_arm))
            findings.extend(self._clipped(measured, label, settings))
            if not on_arm:
                findings.extend(self._steadiness(measured, label, settings, dataset.fps))
            findings.extend(self._blur(measured, label, settings, on_arm=on_arm))
        return findings

    def _brightness(
        self, measured: Measured, label: str, settings: ExposureConfig, *, on_arm: bool
    ) -> list[Finding]:
        if len(measured) < settings.min_episodes:
            return []
        medians = np.array([float(np.median(track.brightness)) for _, track in measured])
        logs = np.log(np.maximum(medians, 1.0))
        limit = math.log(settings.max_brightness_ratio)
        usual = level(logs, limit)
        off = [k for k in range(len(measured)) if abs(logs[k] - usual) > limit]
        if not off:
            return []
        worst = max(off, key=lambda k: abs(logs[k] - usual))
        episodes = [measured[k][0].index for k in off]
        darker = logs[worst] < usual
        return [
            self.finding(
                Severity.INFO if on_arm else Severity.WARNING,
                f"The {label} camera's brightness changes between episodes",
                detail=f"In {episode_list(episodes)} the {label} camera's median brightness differs from "
                "most "
                f"episodes' ({number(math.exp(usual), 0)} of 255) by more than a factor of "
                f"{number(settings.max_brightness_ratio)}; episode {measured[worst][0].index} is "
                f"{'darker' if darker else 'brighter'} at {number(float(medians[worst]), 0)}. A policy "
                f"trained under one lighting can fail under another.{_ON_ARM if on_arm else ''}",
                fix="record under steady light (close the blinds, add a lamp) with a fixed camera exposure "
                "(turn auto-exposure off in the camera settings), or record every lighting on purpose and "
                "in similar amounts.",
                episodes=episodes,
            )
        ]

    def _clipped(self, measured: Measured, label: str, settings: ExposureConfig) -> list[Finding]:
        findings = []
        for name, wording, fix in (
            ("dark", "too dark", "add light or raise the camera's exposure or gain"),
            ("bright", "overexposed", "lower the camera's exposure or move the lamp"),
        ):
            fractions = {e.index: float(np.median(getattr(track, name))) for e, track in measured}
            flagged = {index: value for index, value in fractions.items() if value > settings.max_clipped}
            if not flagged:
                continue
            worst = max(flagged, key=lambda index: flagged[index])
            clipped = "crushed to black" if name == "dark" else "clipped to white"
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera is {wording}",
                    detail=f"In {episode_list(list(flagged))} more than "
                    f"{number(settings.max_clipped * 100, 0)}% of a typical {label} frame is {clipped} (in "
                    f"episode {worst}, {number(flagged[worst] * 100, 0)}%), so there is little left to see.",
                    fix=f"{fix}, then re-record these episodes.",
                    episodes=list(flagged),
                )
            )
        return findings

    def _steadiness(
        self, measured: Measured, label: str, settings: ExposureConfig, fps: float
    ) -> list[Finding]:
        hunting: dict[int, tuple[int, float]] = {}
        jumps: dict[int, tuple[int, float]] = {}
        jump = math.log(settings.jump_ratio)
        window = settings.hunt_window_s * fps
        for episode, track in measured:
            points = turning_points(track.exposure, math.log(settings.hunt_ratio))
            swings, start, _ = densest_swings(points, window)
            if swings >= settings.min_hunt_swings:
                hunting[episode.index] = (swings, start / fps if fps > 0 else 0.0)
                continue
            steps = np.abs(np.nan_to_num(track.gain, nan=0.0))
            if len(steps) and float(steps.max()) > jump:
                frame = int(np.argmax(steps))
                jumps[episode.index] = (frame, math.exp(float(np.nan_to_num(track.gain, nan=0.0)[frame])))
        findings = []
        if hunting:
            worst = max(hunting, key=lambda index: hunting[index][0])
            swings, at = hunting[worst]
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera's exposure hunts",
                    detail=f"In {episode_list(list(hunting))} the {label} camera's brightness swings up and "
                    f"down by at least {number((settings.hunt_ratio - 1) * 100, 0)}% at least "
                    f"{settings.min_hunt_swings} times within "
                    f"{number(settings.hunt_window_s)}\u00a0s (episode "
                    f"{worst}: {plural(swings, 'swing')} from {number(at, 1)}\u00a0s): an auto-exposure that "
                    "never "
                    "settles. The policy sees the same scene flicker.",
                    fix="fix the exposure in the camera settings (auto-exposure off, e.g. with v4l2-ctl on "
                    "Linux) and re-record these episodes.",
                    episodes=list(hunting),
                )
            )
        if jumps:
            worst = max(jumps, key=lambda index: abs(math.log(jumps[index][1])))
            frame, ratio = jumps[worst]
            change = (
                f"{number((1 - ratio) * 100, 0)}% darker"
                if ratio < 1
                else f"{number((ratio - 1) * 100, 0)}% brighter"
            )
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera's brightness jumps",
                    detail=f"In {episode_list(list(jumps))} the {label} camera's brightness changes by more "
                    f"than {number((settings.jump_ratio - 1) * 100, 0)}% from one frame to the next "
                    f"(episode {worst}, frame {frame}: {change}): a light switched or "
                    "the auto-exposure stepped.",
                    fix="keep the lighting steady and the exposure fixed while recording; re-record these "
                    "episodes if the jump hides what the arm is doing.",
                    episodes=list(jumps),
                )
            )
        return findings

    def _blur(
        self, measured: Measured, label: str, settings: ExposureConfig, *, on_arm: bool
    ) -> list[Finding]:
        """Episodes out of focus and, unless the camera rides on the arm, many blurred single frames."""
        sharp = [relative_sharpness(track) for _, track in measured]
        usual = float(np.median(np.concatenate(sharp)))
        if not usual > 0:
            return []
        findings = []
        unfocused: dict[int, float] = {}
        if len(measured) >= settings.min_episodes:
            medians = np.array([float(np.median(values)) for values in sharp])
            typical = float(
                np.exp(level(np.log(np.maximum(medians, 1e-12)), -math.log(settings.focus_ratio)))
            )
            unfocused = {
                measured[k][0].index: float(medians[k] / typical)
                for k in range(len(measured))
                if medians[k] < settings.focus_ratio * typical
            }
        fractions = {
            episode.index: float(np.mean(values < settings.blur_ratio * usual))
            for (episode, _), values in zip(measured, sharp, strict=True)
            if not on_arm and episode.index not in unfocused
        }
        blurred = {
            index: share for index, share in fractions.items() if share > settings.max_blurred_fraction
        }
        if unfocused:
            worst = min(unfocused, key=lambda index: unfocused[index])
            findings.append(
                self.finding(
                    Severity.INFO if on_arm else Severity.WARNING,
                    f"The {label} camera is out of focus",
                    detail=f"In {episode_list(list(unfocused))} the {label} camera's frames are much less "
                    "sharp than in most episodes (median sharpness below "
                    f"{number(settings.focus_ratio * 100, 0)}% of theirs; episode {worst}: "
                    f"{number(unfocused[worst] * 100, 0)}%): the focus slipped or "
                    f"the lens is smudged.{_ON_ARM if on_arm else ''}",
                    fix="clean the lens and lock the focus, then re-record these episodes.",
                    episodes=list(unfocused),
                )
            )
        if blurred:
            worst = max(blurred, key=lambda index: blurred[index])
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera's frames are blurred",
                    detail=f"In {episode_list(list(blurred))} more than "
                    f"{number(settings.max_blurred_fraction * 100, 0)}% of the {label} frames are much less "
                    f"sharp than the camera usually is (below {number(settings.blur_ratio * 100, 0)}% of its "
                    f"median sharpness; episode {worst}: {number(blurred[worst] * 100, 0)}% of its frames): "
                    "motion blur from fast moves or a long exposure.",
                    fix="add light so the camera can use a shorter exposure, or move more slowly while "
                    "recording; re-record the worst episodes.",
                    episodes=list(blurred),
                )
            )
        return findings
