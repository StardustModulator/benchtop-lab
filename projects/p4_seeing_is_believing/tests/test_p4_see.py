# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Behaviour of `see_by_hand.py`: each TODO, checked on small made-up images (nothing is rendered).

These tests check the reference solution by default. To check your own work in the starter, run them from
the project folder with:

    P4_CHECK=starter uv run pytest tests/test_p4_see.py -q

A TODO you have not done yet fails its tests with its hint. The tests check what each function does, not how
it is written, so any correct answer passes.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from types import ModuleType

PROJECT: Final = Path(__file__).resolve().parents[1]
TARGET: Final = os.environ.get("P4_CHECK", "solution").strip() or "solution"


def _load() -> ModuleType:
    if TARGET not in {"starter", "solution"}:
        pytest.fail(f"P4_CHECK must be starter or solution, not {TARGET!r}")
    path = PROJECT / TARGET / "see_by_hand.py"
    spec = importlib.util.spec_from_file_location(f"p4_see_{TARGET}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sbh: Final = _load()


def _frame(height: int = 4, width: int = 6, seed: int = 0) -> npt.NDArray[np.uint8]:
    return np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)


# TODO 1 ---------------------------------------------------------------------------------------------------
def test_todo1_to_unit_puts_colour_first_and_scales_to_one() -> None:
    frame = _frame()
    frame[0, 0] = (0, 128, 255)
    image = sbh.to_unit(frame)
    assert image.shape == (3, 4, 6)
    assert image.dtype == np.float32
    np.testing.assert_allclose(image[:, 0, 0], [0.0, 128 / 255, 1.0], rtol=1e-6)
    # Every pixel and channel lands where it came from, not just the corner.
    np.testing.assert_allclose(image, frame.transpose(2, 0, 1) / 255.0, rtol=1e-6)


def test_todo1_to_unit_does_not_wrap_or_reshape_rows_into_channels() -> None:
    frame = np.zeros((3, 5, 3), dtype=np.uint8)  # 3 rows: a reshape instead of a transpose would pass shape
    frame[:, :, 2] = 255  # pure blue
    image = sbh.to_unit(frame)
    assert image.shape == (3, 3, 5)
    assert float(image[2].min()) == pytest.approx(1.0)
    assert float(image[:2].max()) == pytest.approx(0.0)


# TODO 2 ---------------------------------------------------------------------------------------------------
def test_todo2_normalise_uses_one_mean_and_std_per_channel() -> None:
    image = np.stack([np.full((2, 2), value, dtype=np.float32) for value in (0.485, 0.456 + 0.224, 0.0)])
    out = sbh.normalise(image, sbh.IMAGENET_MEAN, sbh.IMAGENET_STD)
    assert out.shape == image.shape
    np.testing.assert_allclose(out[0], 0.0, atol=1e-6)  # the mean itself maps to 0
    np.testing.assert_allclose(out[1], 1.0, atol=1e-6)  # one standard deviation above maps to 1
    np.testing.assert_allclose(out[2], -0.406 / 0.225, rtol=1e-5)


def test_todo2_normalise_is_not_a_single_mean_for_all_channels() -> None:
    image = np.zeros((3, 1, 2), dtype=np.float32)
    out = sbh.normalise(image, (0.1, 0.2, 0.4), (1.0, 2.0, 4.0))
    np.testing.assert_allclose(out[:, 0, 0], [-0.1, -0.1, -0.1], rtol=1e-6)
    scaled = sbh.normalise(image + 1.0, (0.0, 0.0, 0.0), (1.0, 2.0, 4.0))
    np.testing.assert_allclose(scaled[:, 0, 1], [1, 0.5, 0.25])


# TODO 3 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("size", "kernel", "stride", "padding", "expected"),
    [
        (128, 7, 2, 3, 64),
        (64, 3, 2, 1, 32),
        (5, 3, 1, 0, 3),
        (5, 3, 1, 1, 5),
        (7, 3, 2, 1, 4),
        (1, 3, 2, 1, 1),
    ],
)
def test_todo3_conv_output_size(size: int, kernel: int, stride: int, padding: int, expected: int) -> None:
    assert sbh.conv_output_size(size, kernel, stride, padding) == expected


def test_todo3_resnet18_turns_128_pixels_into_a_4_by_4_grid() -> None:
    assert sbh.feature_grid(128) == [128, 64, 32, 16, 8, 4]  # chapter 2: 16 tokens per camera
    assert sbh.feature_grid(224)[-1] == 7  # ImageNet's own size: the classic 7 x 7
    assert sbh.feature_grid(96)[-1] == 3
    assert sbh.feature_grid(100)[-1] == 4  # odd sides round up, they are not truncated to 3


# TODO 4 ---------------------------------------------------------------------------------------------------
def test_todo4_contrast_factor_one_changes_nothing_and_zero_gives_flat_grey() -> None:
    image = (_frame(seed=3).transpose(2, 0, 1) / 255.0).astype(np.float32)  # independent of TODO 1
    np.testing.assert_allclose(sbh.adjust_contrast(image, 1.0), image, atol=1e-6)
    flat = sbh.adjust_contrast(image, 0.0)
    grey = float(np.tensordot(np.asarray(sbh.LUMA), image, axes=1).mean())
    np.testing.assert_allclose(flat, grey, atol=1e-6)
    assert flat.dtype == np.float32


def test_todo4_contrast_blends_around_the_luma_weighted_grey_and_clips() -> None:
    image = np.zeros((3, 1, 2), dtype=np.float32)
    image[0, 0, 0] = 1.0  # one pure red pixel beside a black one
    grey = 0.2989 / 2  # luma-weighted, not the plain mean of all channels (1/6)
    out = sbh.adjust_contrast(image, 0.5)
    np.testing.assert_allclose(out[0, 0, 0], 0.5 + 0.5 * grey, rtol=1e-5)
    np.testing.assert_allclose(out[1, 0, 1], 0.5 * grey, rtol=1e-5)
    stretched = sbh.adjust_contrast(image, 3.0)
    assert float(stretched.max()) == pytest.approx(1.0)  # clipped, not 3 - 2 × grey
    assert float(stretched.min()) == pytest.approx(0.0)


# TODO 5 ---------------------------------------------------------------------------------------------------
def test_todo5_pixel_change_counts_a_pixel_once_when_any_channel_moves_more_than_32() -> None:
    before = np.full((2, 2, 3), 100, dtype=np.uint8)
    after = before.copy()
    after[0, 0, 0] = 133  # 33 levels: visible
    after[0, 1] = 132  # 32 levels in every channel: not visible (the threshold is strict)
    after[1, 0, 2] = 50  # downwards: uint8 must not wrap round to 206
    mean_abs, visible = sbh.pixel_change(before, after)
    assert visible == pytest.approx(0.5)
    assert mean_abs == pytest.approx((33 + 3 * 32 + 50) / 12)
    assert isinstance(mean_abs, float)
    assert isinstance(visible, float)


def test_todo5_identical_frames_do_not_change() -> None:
    frame = _frame(seed=5)
    assert sbh.pixel_change(frame, frame) == (0.0, 0.0)
