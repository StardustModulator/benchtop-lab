# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/p4_lesson_figures.py: the pixel-change measure, the figure grid and (rendering) a one-seed run."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from p4_lesson_figures import GUTTER, SCALE, VISIBLE, changes, main, tile

if TYPE_CHECKING:
    from pathlib import Path


def test_identical_frames_do_not_change() -> None:
    frame = np.full((4, 4, 3), 100, dtype=np.uint8)
    assert changes(frame, frame.copy()) == (0.0, 0.0)


def test_a_change_counts_as_visible_only_above_the_threshold() -> None:
    before = np.zeros((2, 2, 3), dtype=np.uint8)
    after = before.copy()
    after[0, 0, 0] = VISIBLE  # at the threshold: not visible
    after[1, 1, 2] = VISIBLE + 1  # above it on one channel: visible
    mean, share = changes(before, after)
    assert share == pytest.approx(0.25)
    assert mean == pytest.approx((2 * VISIBLE + 1) / 12)


def test_changes_do_not_wrap_around_uint8() -> None:
    dark, bright = np.zeros((1, 1, 3), np.uint8), np.full((1, 1, 3), 255, np.uint8)
    assert changes(dark, bright) == (255.0, 1.0)
    assert changes(bright, dark) == (255.0, 1.0)


def test_tile_enlarges_by_repeating_pixels_with_transparent_gutters() -> None:
    red = np.zeros((2, 3, 3), np.uint8)
    red[..., 0] = 200
    image = tile([[red, red], [red]])
    assert image.size == (2 * 3 * SCALE + GUTTER, 2 * 2 * SCALE + GUTTER)
    pixels = np.asarray(image)
    assert tuple(pixels[0, 0]) == (200, 0, 0, 255)
    assert pixels[0, 3 * SCALE, 3] == 0  # the gutter is transparent
    assert pixels[-1, -1, 3] == 0  # the short second row leaves its last cell empty


@pytest.mark.render
def test_one_seed_writes_the_figures_and_every_measured_row(tmp_path: Path) -> None:
    assert main(["--seeds", "1", "--out", str(tmp_path)]) == 0
    figures = sorted(p.name for p in (tmp_path / "lesson" / "figures").glob("*.png"))
    assert figures == ["augmentation.png", "cameras.png", "perturbations.png"]
    result = json.loads((tmp_path / "reference" / "pixel-change.json").read_text(encoding="utf-8"))
    assert result["seeds"] == [0]
    rows = result["changes"]
    assert len(rows) == 2 + 4 * 3
    assert rows["camera_pose:2"]["wrist"] == {"mean_abs": 0.0, "visible_share": 0.0}  # the wrist rides along
    assert rows["lighting:3"]["front"]["mean_abs"] > rows["lighting:1"]["front"]["mean_abs"]


def test_seeded_augmentation_is_reproducible_and_leaves_torch_alone() -> None:
    import torch

    from p4_lesson_figures import _augmenter

    frame = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    before = torch.get_rng_state()
    first, second = _augmenter(3), _augmenter(3)
    draws = [first(frame), first(frame)]
    assert np.array_equal(draws[0], second(frame))
    assert np.array_equal(draws[1], second(frame))
    assert torch.equal(torch.get_rng_state(), before)
