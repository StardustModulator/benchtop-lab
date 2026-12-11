# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Behaviour of chapter 4's `lora_by_hand.py`: each TODO, then the whole program.

These tests check the reference solution by default. To check your own work in the starter, run them from
the project folder with:

    P6_CHECK=starter uv run pytest tests/test_p6_lora.py -q

A TODO you have not done yet fails its tests with its hint. The tests check what each function does, not how
it is written, so any correct answer passes.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from types import ModuleType

PROJECT: Final = Path(__file__).resolve().parents[1]
Array = npt.NDArray[np.float64]
TARGET: Final = os.environ.get("P6_CHECK", "solution").strip() or "solution"


def _load() -> ModuleType:
    if TARGET not in {"starter", "solution"}:
        pytest.fail(f"P6_CHECK must be starter or solution, not {TARGET!r}")
    path = PROJECT / TARGET / "lora_by_hand.py"
    spec = importlib.util.spec_from_file_location(f"p6_lora_{TARGET}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lbh: Final = _load()


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


def _adapter(d: int = 6, k: int = 5, r: int = 2) -> tuple[Array, Array, Array]:
    """A frozen W and an adapter with a non-zero B, drawn directly (independent of TODO 2)."""
    rng = _rng()
    return rng.normal(size=(d, k)), rng.normal(size=(r, k)), rng.normal(size=(d, r))


# TODO 1 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("d", "k", "r", "expected"),
    [(1000, 1000, 16, 32_000), (1000, 1000, 4, 8_000), (256, 192, 8, 3_584), (3, 5, 1, 8), (7, 2, 2, 18)],
)
def test_todo1_counts_the_entries_of_b_and_a(d: int, k: int, r: int, expected: int) -> None:
    assert lbh.lora_parameters(d, k, r) == expected


def test_todo1_matches_chapter_4s_recorded_arithmetic() -> None:
    record = (PROJECT / "reference" / "smolvla-parts.txt").read_text(encoding="utf-8")
    for r in (4, 16, 64):
        recorded = re.search(rf"LoRA, r = {r}\s+([\d,]+) =", record)
        assert recorded, r
        assert lbh.lora_parameters(1000, 1000, r) == int(recorded[1].replace(",", ""))


# TODO 2 ---------------------------------------------------------------------------------------------------
def test_todo2_shapes_b_zero_and_a_random() -> None:
    a, b = lbh.init_adapter(_rng(), 6, 5, 3)
    assert a.shape == (3, 5)
    assert b.shape == (6, 3)
    assert not b.any(), "B must start at zero, so the adapted layer starts as the pretrained one"
    assert np.isfinite(a).all()
    assert np.abs(a).min() > 0


def test_todo2_a_has_the_documented_spread() -> None:
    a, _ = lbh.init_adapter(_rng(), 4, 400, 50)
    assert a.std() == pytest.approx(1 / np.sqrt(400), rel=0.05)
    assert abs(a.mean()) < 0.01


def test_todo2_draws_from_the_generator_it_is_given() -> None:
    first, _ = lbh.init_adapter(_rng(1), 6, 5, 2)
    again, _ = lbh.init_adapter(_rng(1), 6, 5, 2)
    other, _ = lbh.init_adapter(_rng(2), 6, 5, 2)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


# TODO 3 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [1.0, 2.0, 16.0])
def test_todo3_merge_adds_the_scaled_product(alpha: float) -> None:
    w, a, b = _adapter()
    expected = w + (alpha / 2) * (b @ a)
    np.testing.assert_allclose(lbh.merge(w, a, b, alpha), expected, rtol=1e-12, atol=1e-12)


def test_todo3_merge_leaves_the_frozen_matrix_alone() -> None:
    w, a, b = _adapter()
    kept = w.copy()
    merged = lbh.merge(w, a, b, 4.0)
    np.testing.assert_array_equal(w, kept)
    assert merged is not w


def test_todo3_a_zero_b_merges_to_the_pretrained_matrix() -> None:
    w, a, b = _adapter()
    np.testing.assert_array_equal(lbh.merge(w, a, np.zeros_like(b), 8.0), w)


# TODO 4 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [1.0, 2.0, 16.0])
def test_todo4_adapted_is_w_x_plus_the_scaled_correction(alpha: float) -> None:
    w, a, b = _adapter()
    x = _rng(3).normal(size=(5, 4))
    expected = w @ x + (alpha / 2) * (b @ a @ x)
    out = lbh.adapted(w, a, b, x, alpha)
    assert out.shape == (6, 4)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def test_todo4_uses_the_rank_of_the_adapter_given() -> None:
    w, _, _ = _adapter()
    rng = _rng(4)
    a, b = rng.normal(size=(3, 5)), rng.normal(size=(6, 3))
    x = rng.normal(size=(5, 2))
    np.testing.assert_allclose(lbh.adapted(w, a, b, x, 6.0), w @ x + 2.0 * (b @ a @ x), rtol=1e-12)


def test_todo4_agrees_with_the_merged_matrix() -> None:
    w, a, b = _adapter()
    x = _rng(5).normal(size=(5, 9))
    np.testing.assert_allclose(lbh.adapted(w, a, b, x, 3.0), lbh.merge(w, a, b, 3.0) @ x, atol=1e-12)


# The whole program ----------------------------------------------------------------------------------------
def _run(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = lbh.main(list(args))
    return code, out.getvalue(), err.getvalue()


def _rows(text: str) -> dict[int, list[str]]:
    rows = [line.split() for line in text.splitlines() if line[:4].strip().isdigit()]
    return {int(row[0]): row for row in rows}


def test_training_reaches_the_best_any_rank_can_and_no_better() -> None:
    code, out, _ = _run("--ranks", "2", "8", "--steps", "5000")
    assert code == 0
    rows = _rows(out)
    for rank, row in rows.items():
        before, after, best = (float(value) for value in row[3:6])
        assert before == 1.0, "a fresh adapter (B = 0) has learned none of the change"
        assert after >= best - 1e-3, "no rank-r adapter beats the truncated SVD (Eckart-Young)"
        assert after <= best + 2e-3, rank
    assert float(rows[2][5]) > 0.3
    assert float(rows[8][5]) == 0.0
    assert out.rstrip().endswith("random inputs: yes")


def test_too_large_a_scale_is_reported_as_diverged() -> None:
    code, out, _ = _run("--ranks", "2", "--alpha", "200", "--steps", "200")
    assert code == 0
    assert "diverged" in out
    assert "every adapter diverged: nothing to merge" in out


@pytest.mark.parametrize("args", [("--ranks", "0"), ("--ranks", "193"), ("--steps", "-1")])
def test_out_of_range_settings_are_refused(args: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit, match="error:"):
        _run(*args)


@pytest.mark.skipif(TARGET != "solution", reason="the recorded output is the solution's")
def test_the_solution_prints_the_recorded_output() -> None:
    code, out, _ = _run()
    assert code == 0
    assert out == (PROJECT / "reference" / "lora-by-hand.txt").read_text(encoding="utf-8")
