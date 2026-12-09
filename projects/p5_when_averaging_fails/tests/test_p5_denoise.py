# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Behaviour of chapter 4's `denoise_by_hand.py`: each TODO, then the whole sampler.

These tests check the reference solution by default. To check your own work in the starter, run them from
the project folder with:

    P5_CHECK=starter uv run pytest tests/test_p5_denoise.py -q

A TODO you have not done yet fails its tests with its hint. The tests check what each function does, not how
it is written, so any correct answer passes.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

if TYPE_CHECKING:
    from types import ModuleType

PROJECT: Final = Path(__file__).resolve().parents[1]
TARGET: Final = os.environ.get("P5_CHECK", "solution").strip() or "solution"


def _load() -> ModuleType:
    if TARGET not in {"starter", "solution"}:
        pytest.fail(f"P5_CHECK must be starter or solution, not {TARGET!r}")
    path = PROJECT / TARGET / "denoise_by_hand.py"
    spec = importlib.util.spec_from_file_location(f"p5_denoise_{TARGET}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dbh: Final = _load()


# TODO 1 ---------------------------------------------------------------------------------------------------
def test_todo1_regression_answers_the_mean() -> None:
    assert dbh.regression_answer(np.array([-1.0, 1.0])) == pytest.approx(0.0)
    # Not the median and not the most common value: squared error is minimised by the mean.
    assert dbh.regression_answer(np.array([-1.0, -1.0, 1.0, 1.0, 10.0])) == pytest.approx(2.0)
    assert isinstance(dbh.regression_answer(np.array([3.0])), float)


# TODO 2 ---------------------------------------------------------------------------------------------------
def test_todo2_add_noise_keeps_the_signal_at_alpha_bar_one_and_only_noise_at_zero() -> None:
    clean, noise = np.array([1.0, -2.0]), np.array([0.5, 0.25])
    np.testing.assert_allclose(dbh.add_noise(clean, 1.0, noise), clean)
    np.testing.assert_allclose(dbh.add_noise(clean, 0.0, noise), noise)
    np.testing.assert_allclose(dbh.add_noise(clean, 0.36, noise), 0.6 * clean + 0.8 * noise)


def test_todo2_add_noise_keeps_unit_variance() -> None:
    rng = np.random.default_rng(1)
    clean, noise = rng.normal(size=200_000), rng.normal(size=200_000)
    assert float(np.var(dbh.add_noise(clean, 0.3, noise))) == pytest.approx(1.0, abs=0.02)


# TODO 3 ---------------------------------------------------------------------------------------------------
def test_todo3_almost_clean_input_returns_the_nearest_demonstration() -> None:
    demos = np.array([-1.0, 1.0])
    out = dbh.ideal_denoiser(np.array([-0.9, 0.8]), 0.9999, demos)
    np.testing.assert_allclose(out, [-1.0, 1.0], atol=1e-6)


def test_todo3_pure_noise_returns_the_average_of_every_demonstration() -> None:
    demos = np.array([-1.0, -1.0, 1.0, 3.0])
    out = dbh.ideal_denoiser(np.array([-2.0, 0.0, 2.0]), 1e-12, demos)
    np.testing.assert_allclose(out, np.full(3, demos.mean()), atol=1e-4)


def test_todo3_weights_are_normalised_and_do_not_overflow() -> None:
    demos = np.array([-1.0, 1.0])
    out = dbh.ideal_denoiser(np.array([1e4, -1e4, 0.0]), 0.5, demos)
    assert out.shape == (3,)
    assert np.all(np.isfinite(out)), "subtract each row's largest logit before np.exp"
    np.testing.assert_allclose(out, [1.0, -1.0, 0.0], atol=1e-9)


# TODO 4 ---------------------------------------------------------------------------------------------------
def test_todo4_the_last_step_returns_the_clean_guess() -> None:
    noisy, guess = np.array([0.3, -0.7]), np.array([1.0, -1.0])
    np.testing.assert_allclose(dbh.ddim_step(noisy, guess, 0.5, 1.0), guess)


def test_todo4_a_right_guess_moves_to_the_next_level_with_the_same_noise() -> None:
    clean, noise = np.array([1.0, -1.0]), np.array([0.2, -1.3])
    noisy = math.sqrt(0.2) * clean + math.sqrt(0.8) * noise
    expected = math.sqrt(0.7) * clean + math.sqrt(0.3) * noise
    np.testing.assert_allclose(dbh.ddim_step(noisy, clean, 0.2, 0.7), expected)


# The whole sampler ---------------------------------------------------------------------------------------
def test_ten_steps_land_on_the_routes_and_one_step_in_the_wall() -> None:
    rng = np.random.default_rng(0)
    demos = dbh.demonstrations(rng, 200)
    left_data = float(np.mean(demos < 0))
    left, right, wall = dbh.shares(dbh.sample(rng, demos, samples=1000, steps=10))
    assert wall < 0.02
    assert left == pytest.approx(left_data, abs=0.03)  # the routes keep the demonstrations' split (not 50/50)
    assert right == pytest.approx(1 - left_data, abs=0.03)
    assert dbh.shares(dbh.sample(rng, demos, samples=1000, steps=1))[2] > 0.95


def test_one_route_only_never_reaches_the_other() -> None:
    rng = np.random.default_rng(3)
    demos = -1.0 + 0.1 * rng.normal(size=50)
    left, right, _ = dbh.shares(dbh.sample(rng, demos, samples=300, steps=10))
    assert (left, right) == (pytest.approx(1.0, abs=0.01), 0.0)


def test_more_samples_than_one_chunk_are_all_drawn() -> None:
    rng = np.random.default_rng(5)
    demos = dbh.demonstrations(rng, 40)
    drawn = dbh.sample(rng, demos, samples=dbh.CHUNK * 2 + 7, steps=4)
    assert drawn.shape == (dbh.CHUNK * 2 + 7,)
    assert np.all(np.isfinite(drawn))
