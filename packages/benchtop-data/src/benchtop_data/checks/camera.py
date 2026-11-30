# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D13 · Camera stability: a static camera that moved between episodes.

A policy learns where things are from the pixels, so a camera that was bumped, sagged on a loose mount or was
put back slightly differently after a break shows it a different picture of the same scene. For each static
camera the doctor takes each episode's background plate (the arm mostly disappears from it), matches its
features against the first episode's, and fits the shift, rotation and zoom that the background agrees on
(`benchtop_data.matching`). Episodes whose camera sits farther than a tolerance from where it is in most
episodes are reported. Cameras on the arm (a wrist camera) move by design and are left out.
"""

from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import delete_command, episode_list, number, plural
from benchtop_data.checks._video import camera_label, densest_group, tracks, video_skip_reason
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset
from benchtop_data.matching import SimilarityFit, frame_points, match_images
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["CameraCheck"]

_MIN_EPISODES: Final = 2
_SHOWN_TURN_DEG: Final = 0.5

type ComplexArray = npt.NDArray[np.complex128]


class CameraCheck(Check):
    """D13: each static camera stays where it was mounted, episode after episode."""

    id = "D13"
    title = "Camera stability"
    catches = "A static camera that moved between episodes (bumped, loose or put back differently)"
    weight = 10

    def static_cameras(self, dataset: DoctorDataset, config: DoctorConfig) -> list[str]:
        """The measured cameras that are not on the arm."""
        mounted = [word.lower() for word in config.camera.arm_mounted]
        return [
            camera
            for camera in dataset.camera_names
            if tracks(dataset, camera) and not any(word in camera.lower() for word in mounted)
        ]

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        reason = video_skip_reason(dataset)
        if reason is not None:
            return reason
        cameras = self.static_cameras(dataset, config)
        if not cameras:
            return "every measured camera rides on the arm (a wrist camera), so its view moves by design"
        if all(len(tracks(dataset, camera)) < _MIN_EPISODES for camera in cameras):
            return "comparing camera poses needs at least 2 episodes with frames"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        findings: list[Finding] = []
        for camera in self.static_cameras(dataset, config):
            findings.extend(self._camera(dataset, config, camera))
        return findings

    def _camera(self, dataset: DoctorDataset, config: DoctorConfig, camera: str) -> list[Finding]:
        settings = config.camera
        measured = tracks(dataset, camera)
        if len(measured) < _MIN_EPISODES:
            return []
        first, reference = measured[0]
        fits: dict[int, SimilarityFit] = {first.index: SimilarityFit(1 + 0j, 0j, 0, 0)}
        unmatched: list[int] = []
        for episode, track in measured[1:]:
            fit = None
            if track.plate.shape == reference.plate.shape:
                fit = match_images(reference.plate, track.plate, seed=episode.index)
            if fit is None or fit.inliers < settings.min_inliers:
                unmatched.append(episode.index)
            else:
                fits[episode.index] = fit
        label = camera_label(camera)
        if len(fits) < max(2, (len(measured) + 1) // 2):
            return [
                self.finding(
                    Severity.INFO,
                    f"Could not measure where the {label} camera points",
                    detail=f"Only {plural(len(fits), 'episode')} of {len(measured)} share enough background "
                    f"features with episode {first.index} to measure the {label} camera's pose (at least "
                    f"{settings.min_inliers} must agree). The background may be too plain or too dark, or "
                    "the camera moves with the arm.",
                    fix="if the camera rides on the arm, add a word of its name to "
                    "DoctorConfig.camera.arm_mounted; otherwise check that the scene has some texture.",
                )
            ]
        height, width = reference.plate.shape
        points = frame_points(height, width)
        indices = list(fits)
        mapped: ComplexArray = np.stack([fits[index].apply(points) for index in indices])
        distances = np.abs(mapped[:, None, :] - mapped[None, :, :]).max(axis=2) / width
        group = densest_group(distances, settings.max_shift)
        usual = np.median(mapped[group].real, axis=0) + 1j * np.median(mapped[group].imag, axis=0)
        deviation = np.abs(mapped - usual[None, :]).max(axis=1) / width
        turn = np.array([fits[index].rotation_deg for index in indices])
        turn = turn - float(np.median(turn[group]))
        moved = {index: (float(deviation[k]), float(turn[k])) for k, index in enumerate(indices)}
        moved = {index: value for index, value in moved.items() if value[0] > settings.max_shift}
        findings = []
        if moved:
            findings.append(self._moved(dataset, label, moved, reference.width, settings.max_shift))
        if unmatched:
            delete = delete_command(dataset.repo_id, dataset.path, unmatched)
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"The {label} camera's view changed beyond recognition",
                    detail=f"In {episode_list(unmatched)} fewer than {settings.min_inliers} background "
                    f"features match the other episodes: the {label} camera was moved a long way, turned to "
                    "another part of the scene, or something (a hand, a cloth, the lights) changed the view.",
                    fix="look at these episodes' videos; if the view really changed, re-record them from the "
                    f"usual camera position or delete them: {delete},",
                    episodes=unmatched,
                )
            )
        return findings

    def _moved(
        self,
        dataset: DoctorDataset,
        label: str,
        moved: dict[int, tuple[float, float]],
        width: int,
        limit: float,
    ) -> Finding:
        worst = max(moved, key=lambda index: moved[index][0])
        shift, turn = moved[worst]
        rotation = f", turned by {number(abs(turn), 1)}°" if abs(turn) >= _SHOWN_TURN_DEG else ""
        delete = delete_command(dataset.repo_id, dataset.path, list(moved))
        size = f"{number(shift * width, 1)} px ({number(shift * 100, 1)}% of the image width{rotation})"
        tolerance = f"{number(limit * 100, 1)}% of the width"
        if len(moved) == 1:
            evidence = (
                f"In episode {worst} the {label} camera's picture is shifted by {size} from where it is in "
                f"most episodes (the tolerance is {tolerance})."
            )
        else:
            evidence = (
                f"In {episode_list(list(moved))} the {label} camera's picture is shifted from where it is in "
                f"most episodes by more than {tolerance}; the most in episode {worst}, by {size}."
            )
        return self.finding(
            Severity.WARNING,
            f"The {label} camera moved",
            detail=f"{evidence} A policy that learned positions from the usual view sees the scene in the "
            "wrong place.",
            fix="fix the camera rigidly (a clamp or a printed mount) and re-record these episodes, or delete "
            f"them: {delete}. If the change was deliberate "
            "(to vary the viewpoint), keep them.",
            episodes=list(moved),
        )
