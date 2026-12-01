# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D14 · Exposure and blur: lighting changes, hunting, clipping and blur are caught; a moving arm is not."""

import math
from collections.abc import Sequence

import numpy as np
import pytest

from benchtop_data import DoctorConfig, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks._video import arm_mounted
from benchtop_data.synthetic import synthetic_dataset
from benchtop_data.synthetic_video import (
    Filmed,
    attach_tracks,
    blurred,
    film_wrist,
    reference_film,
    with_gain,
    with_sweep,
)
from benchtop_data.vision import CameraTrack, measure_frames

type Frames = list[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]]


@pytest.fixture
def filmed() -> Filmed:
    return reference_film()


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, only=["D14"], config=config).findings)


def _gained(filmed: Filmed, position: int, gains: Sequence[float]) -> DoctorDataset:
    return filmed.with_frames(position, with_gain(filmed.frames[position], gains))


def test_steady_sharp_frames_pass(filmed: Filmed) -> None:
    report = run_checks(filmed.dataset, only=["D14"])
    assert report.checks[0].status == "passed"


@pytest.mark.parametrize(("gain", "word"), [(0.55, "darker"), (1.6, "brighter")])
def test_a_differently_lit_episode_is_found(filmed: Filmed, gain: float, word: str) -> None:
    frames = len(filmed.frames[3])
    (finding,) = _findings(_gained(filmed, 3, [gain] * frames))
    assert finding.title == "The front camera's brightness changes between episodes"
    assert finding.episodes == (3,)
    assert word in finding.detail
    assert finding.severity is Severity.WARNING


def test_a_small_lighting_difference_passes(filmed: Filmed) -> None:
    assert not _findings(_gained(filmed, 3, [1.15] * len(filmed.frames[3])))


def test_a_brightness_jump_is_found(filmed: Filmed) -> None:
    frames = len(filmed.frames[1])
    gains = [1.0] * 40 + [0.78] * (frames - 40)  # the light dims at frame 40
    (finding,) = _findings(_gained(filmed, 1, gains))
    assert finding.title == "The front camera's brightness jumps"
    assert finding.episodes == (1,)
    assert "frame 40: 22% darker" in finding.detail


def test_exposure_hunting_is_found(filmed: Filmed) -> None:
    frames = len(filmed.frames[2])
    gains = 1.0 + 0.15 * np.sin(2 * math.pi * np.arange(frames) / 12)  # a full swing every 0.4 s
    (finding,) = _findings(_gained(filmed, 2, gains.tolist()))
    assert finding.title == "The front camera's exposure hunts"
    assert finding.episodes == (2,)


def test_slow_drift_in_exposure_is_not_hunting(filmed: Filmed) -> None:
    frames = len(filmed.frames[2])
    gains = np.linspace(1.0, 1.12, frames)  # daylight changing slowly
    assert not _findings(_gained(filmed, 2, gains.tolist()))


@pytest.mark.parametrize(("gain", "title"), [(0.08, "too dark"), (3.0, "overexposed")])
def test_clipped_episodes_are_found(filmed: Filmed, gain: float, title: str) -> None:
    findings = _findings(_gained(filmed, 5, [gain] * len(filmed.frames[5])))
    clipped = [f for f in findings if f.title == f"The front camera is {title}"]
    assert [f.episodes for f in clipped] == [(5,)]


def test_motion_blur_is_found(filmed: Filmed) -> None:
    frames: Frames = list(filmed.frames[4])
    for k in range(30, 60):  # a second of fast moves
        frames[k] = blurred(frames[k], 2)
    (finding,) = _findings(filmed.with_frames(4, frames))
    assert finding.title == "The front camera's frames are blurred"
    assert finding.episodes == (4,)


def test_a_few_blurred_frames_pass(filmed: Filmed) -> None:
    frames: Frames = list(filmed.frames[4])
    for k in range(30, 34):
        frames[k] = blurred(frames[k], 2)
    assert not _findings(filmed.with_frames(4, frames))


def test_an_out_of_focus_episode_is_found_once(filmed: Filmed) -> None:
    frames = [blurred(frame, 1) for frame in filmed.frames[0]]
    (finding,) = _findings(filmed.with_frames(0, frames))
    assert finding.title == "The front camera is out of focus"
    assert finding.episodes == (0,)


def test_a_darker_episode_is_not_mistaken_for_blur(filmed: Filmed) -> None:
    findings = _findings(_gained(filmed, 3, [0.6] * len(filmed.frames[3])))
    assert [f.title for f in findings] == ["The front camera's brightness changes between episodes"]


def test_thresholds_are_configurable(filmed: Filmed) -> None:
    dimmer = _gained(filmed, 3, [0.8] * len(filmed.frames[3]))
    assert not _findings(dimmer)
    strict = DoctorConfig.model_validate({"exposure": {"max_brightness_ratio": 1.1}})
    assert [f.episodes for f in _findings(dimmer, strict)] == [(3,)]


def test_brightness_needs_enough_episodes(filmed: Filmed) -> None:
    dark = _gained(filmed, 3, [0.5] * len(filmed.frames[3]))
    lenient = DoctorConfig.model_validate({"exposure": {"min_episodes": 7}})
    assert not _findings(dark, lenient)


@pytest.fixture(scope="module")
def wrist_tracks() -> tuple[DoctorDataset, list[CameraTrack]]:
    """A fast teleoperated sweep (±40° pan, once a second) filmed from the hand: the view never rests."""
    dataset = with_sweep(synthetic_dataset(6, seed=21), amplitude_deg=40.0, period_s=1.0)
    return dataset, [measure_frames(film_wrist(dataset, position, seed=3)) for position in range(6)]


def _named(base: tuple[DoctorDataset, list[CameraTrack]], camera: str) -> DoctorDataset:
    dataset, measured = base
    return attach_tracks(dataset, {position: {camera: track} for position, track in enumerate(measured)})


def test_a_sweeping_view_is_not_mistaken_for_exposure_trouble_on_a_wrist_camera(
    wrist_tracks: tuple[DoctorDataset, list[CameraTrack]],
) -> None:
    """From a static camera these frames would mean hunting and a lighting change; from the hand, not."""
    static = _findings(_named(wrist_tracks, "observation.images.front"))
    assert {f.title for f in static if f.severity is Severity.WARNING} >= {
        "The front camera's exposure hunts",
        "The front camera's brightness changes between episodes",
    }
    report = run_checks(_named(wrist_tracks, "observation.images.wrist"), only=["D14"])
    assert report.score == 100
    assert report.findings
    for finding in report.findings:
        assert finding.severity is Severity.INFO
        assert "rides on the arm" in finding.detail
    assert "hunts" not in " ".join(f.title for f in report.findings)


def test_a_wrist_camera_is_still_checked_for_clipping(
    wrist_tracks: tuple[DoctorDataset, list[CameraTrack]],
) -> None:
    frames = film_wrist(wrist_tracks[0], 2, seed=3)
    dark = attach_tracks(
        _named(wrist_tracks, "observation.images.wrist"),
        {2: {"observation.images.wrist": measure_frames(with_gain(frames, [0.08] * len(frames)))}},
    )
    titles = {f.title: f for f in _findings(dark)}
    finding = titles["The wrist camera is too dark"]
    assert finding.severity is Severity.WARNING
    assert finding.episodes == (2,)


@pytest.mark.parametrize(
    ("camera", "on_the_arm"),
    [
        ("observation.images.wrist", True),
        ("observation.images.wristcam", True),
        ("observation.images.cam_wrist", True),
        ("observation.images.leftWrist", True),
        ("observation.images.HandCam", True),
        ("observation.images.gripper-left", True),
        ("observation.images.front", False),
        ("observation.images.secondhand", False),
        ("observation.images.overhand_top", False),
    ],
)
def test_arm_mounted_matches_the_start_of_a_word(camera: str, on_the_arm: bool) -> None:
    """Regression (S34 cross-review): a substring test called `secondhand` a wrist camera."""
    assert arm_mounted(camera, DoctorConfig().camera) is on_the_arm


def test_the_arm_mounted_words_decide(wrist_tracks: tuple[DoctorDataset, list[CameraTrack]]) -> None:
    """`camera.arm_mounted` names the cameras on the arm; matching ignores case."""
    hand_cam = _named(wrist_tracks, "observation.images.HandCam")
    assert all(f.severity is Severity.INFO for f in _findings(hand_cam))
    static = DoctorConfig.model_validate({"camera": {"arm_mounted": []}})
    assert any(f.severity is Severity.WARNING for f in _findings(hand_cam, static))
