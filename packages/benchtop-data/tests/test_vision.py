# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Frame measurements and feature matching: the inputs of D13–D15."""

import math

import numpy as np
import pytest

from benchtop_data.matching import corners, frame_points, match_images
from benchtop_data.synthetic import synthetic_dataset
from benchtop_data.synthetic_video import CameraPose, Scene, blurred, film_episode, frozen, with_gain
from benchtop_data.vision import ANALYSIS_WIDTH, CameraTrack, analysis_luma, measure_frames, sharpness


def _frames(count: int = 12, seed: int = 0) -> list[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]]:
    state = synthetic_dataset(1, seed=seed).episodes[0].values["observation.state"]
    rng = np.random.default_rng(seed)
    return [Scene().render(row, CameraPose(), rng) for row in state[20 : 20 + count]]  # the arm moves


def test_luma_of_colour_and_gray_frames() -> None:
    red = np.zeros((4, 6, 3), np.uint8)
    red[..., 0] = 200
    assert np.allclose(analysis_luma(red), 0.299 * 200, atol=1e-3)
    gray = np.full((4, 6), 77, np.uint8)
    assert np.allclose(analysis_luma(gray), 77)
    rgba = np.concatenate([red, np.full((4, 6, 1), 255, np.uint8)], axis=2)
    assert np.allclose(analysis_luma(rgba), analysis_luma(red))


def test_wide_frames_are_reduced_by_block_averaging() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, 1::2] = 100  # alternate columns: averaging 2×2 blocks gives 50 everywhere
    luma = analysis_luma(frame)
    assert luma.shape == (240, ANALYSIS_WIDTH)
    assert np.allclose(luma, 50, atol=1e-3)
    assert analysis_luma(np.zeros((5, 700), np.uint8)).shape == (1, 233)  # factor ceil(700 / 320) = 3


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((4, 4, 3), np.float32),
        np.zeros((4, 4, 2), np.uint8),
        np.zeros(4, np.uint8),
        np.zeros((0, 4), np.uint8),
    ],
)
def test_unusable_frames_are_refused(frame: np.ndarray[tuple[int, ...], np.dtype[np.generic]]) -> None:
    with pytest.raises(ValueError, match="camera frames"):
        analysis_luma(frame)


def test_sharpness_falls_with_blur_and_needs_three_pixels() -> None:
    frame = _frames(1)[0]
    sharp = sharpness(analysis_luma(frame))
    assert sharpness(analysis_luma(blurred(frame, 2))) < 0.3 * sharp
    assert sharpness(np.zeros((2, 9), np.float32)) == 0.0


def test_measure_frames_series() -> None:
    frames = _frames(12)
    track = measure_frames(iter(frames))  # consumed one at a time
    assert track.n_frames == 12
    assert (track.height, track.width) == (120, 160)
    assert math.isnan(track.change[0])
    assert track.gain[0] == 0.0
    assert np.all(track.change[1:] < 0.05)
    assert np.all(np.abs(track.gain[1:]) < 0.01)
    assert 60 < track.brightness.mean() < 200
    assert track.plate.dtype == np.uint8
    assert track.plate.shape == (120, 160)


def test_gain_measures_exposure_and_ignores_the_moving_arm() -> None:
    frames = _frames(6)
    brighter = with_gain(frames, [1.0, 1.0, 1.0, 1.25, 1.25, 1.25])
    track = measure_frames(brighter)
    assert track.gain[3] == pytest.approx(math.log(1.25), abs=0.02)
    assert np.all(np.abs(np.delete(track.gain, 3)) < 0.01)
    assert track.exposure[-1] == pytest.approx(math.log(1.25), abs=0.03)


def test_gain_is_the_brightness_ratio_on_dark_pixels_too() -> None:
    """A ×1.2 step on dim but usable pixels (luma 30 → 36) is log(1.2), not the smaller log1p difference
    that kept it under D14's `jump_ratio` (S34 cross-review regression)."""
    dim = np.full((60, 80), 30, np.uint8)
    track = measure_frames([dim, np.full_like(dim, 36)])
    assert track.gain[1] == pytest.approx(math.log(1.2), abs=1e-6)


def test_copies_change_nothing_and_dark_frames_have_no_gain() -> None:
    frames = _frames(6)
    track = measure_frames(frozen(frames, 1, 5))
    assert track.change[2:5].tolist() == [0.0, 0.0, 0.0]
    black = [np.zeros((8, 8, 3), np.uint8)] * 3
    dark = measure_frames(black)
    assert np.isnan(dark.gain[1:]).all()
    assert dark.dark.tolist() == [1.0, 1.0, 1.0]
    assert dark.exposure.tolist() == [0.0, 0.0, 0.0]


def test_plate_removes_the_moving_arm() -> None:
    dataset = synthetic_dataset(1, seed=4)
    frames = film_episode(dataset, 0, scene=Scene(noise=0.0))
    plate = measure_frames(frames).plate.astype(np.float64)
    background = np.median(np.stack([analysis_luma(f) for f in frames]), axis=0)
    assert np.mean(np.abs(plate - background) > 20) < 0.02
    long = frames * 5  # more frames than the plate keeps: it stays evenly spaced
    assert measure_frames(long).plate.shape == plate.shape


def test_measure_frames_refuses_empty_and_changing_sizes() -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        measure_frames([])
    with pytest.raises(ValueError, match="frame 1 is"):
        measure_frames([np.zeros((8, 8, 3), np.uint8), np.zeros((8, 9, 3), np.uint8)])


def test_track_series_must_have_one_length() -> None:
    series = np.zeros(3)
    with pytest.raises(ValueError, match="same length"):
        CameraTrack(8, 8, series, series, series, series, np.zeros(2), series, np.zeros((8, 8), np.uint8))


@pytest.mark.parametrize(
    ("pose", "shift"),
    [
        (CameraPose(shift_x=0.05), 8.0),
        (CameraPose(shift_y=-0.03), 4.8),
        (CameraPose(shift_x=0.02, rotation_deg=2.0), None),
        (CameraPose(zoom=1.05), None),
    ],
)
def test_matching_recovers_the_camera_motion(pose: CameraPose, shift: float | None) -> None:
    dataset = synthetic_dataset(1, seed=2)
    scene = Scene(seed=2)
    reference = measure_frames(film_episode(dataset, 0, scene=scene)).plate
    moved = measure_frames(film_episode(dataset, 0, scene=scene, pose=pose)).plate
    fit = match_images(reference, moved)
    assert fit is not None
    assert fit.inliers >= 20
    assert fit.spread >= 0.5  # the whole background agrees, not one corner of it
    assert fit.rotation_deg == pytest.approx(pose.rotation_deg, abs=0.3)
    assert fit.scale == pytest.approx(pose.zoom, abs=0.01)
    centre = frame_points(*reference.shape)[-1]
    expected = complex(pose.shift_x, pose.shift_y) * reference.shape[1]
    assert abs(fit.apply(np.array([centre]))[0] - centre - expected) < 0.8
    if shift is not None:
        assert abs(fit.b) == pytest.approx(shift, abs=0.8)


def test_matching_is_reproducible_and_refuses_mismatched_images() -> None:
    plate = measure_frames(_frames(3)).plate
    assert match_images(plate, plate) == match_images(plate, plate)
    with pytest.raises(ValueError, match="same size"):
        match_images(plate, plate[:-1])


def test_plain_images_have_no_corners_or_matches() -> None:
    flat = np.full((60, 80), 128, np.uint8)
    assert corners(flat).shape == (0, 2)
    assert corners(np.zeros((10, 10))).shape == (0, 2)  # too small for a patch
    assert match_images(flat, flat) is None


def test_unrelated_scenes_do_not_match() -> None:
    dataset = synthetic_dataset(1, seed=2)
    first = measure_frames(film_episode(dataset, 0, scene=Scene(seed=1))).plate
    second = measure_frames(film_episode(dataset, 0, scene=Scene(seed=99))).plate
    fit = match_images(first, second)
    assert fit is None or fit.inliers < 12
