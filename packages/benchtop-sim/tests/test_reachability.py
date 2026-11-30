# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The workspace map and reachable-target sampler, and the command-line tool's output."""

from __future__ import annotations

import io
import os
import re
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim.kinematics import so101_chain
from benchtop_sim.reachability import (
    MAX_CELLS,
    ReachabilityMap,
    reachability_map,
    sample_reachable_targets,
    voxelise,
)
from benchtop_sim.reachability_cli import main, summary

if TYPE_CHECKING:
    from pathlib import Path

CHAIN = so101_chain()
WORKSPACE = reachability_map(CHAIN, samples=40_000, voxel_size=0.02, seed=3)
ANSI = re.compile(r"\x1b\[")


def test_map_is_seeded_and_covers_the_kept_samples() -> None:
    again = reachability_map(CHAIN, samples=40_000, voxel_size=0.02, seed=3)
    np.testing.assert_array_equal(again.counts, WORKSPACE.counts)
    other = reachability_map(CHAIN, samples=40_000, voxel_size=0.02, seed=4)
    assert not np.array_equal(other.counts, WORKSPACE.counts) or other.counts.shape != WORKSPACE.counts.shape
    assert int(WORKSPACE.counts.sum()) == WORKSPACE.kept
    assert 0 < WORKSPACE.kept < WORKSPACE.samples == 40_000
    assert WORKSPACE.volume == pytest.approx(np.count_nonzero(WORKSPACE.counts) * 0.02**3)


def test_every_kept_tool_position_is_inside_a_reachable_voxel() -> None:
    q = CHAIN.random_configurations(np.random.default_rng(3), 40_000)
    positions, _ = CHAIN.fk_batch(q)
    kept = positions[positions[:, 2] >= 0.0]
    assert WORKSPACE.contains(kept).all()


def test_contains_is_false_far_away_and_below_the_table() -> None:
    inside = WORKSPACE.contains([[0.25, 0.0, 0.1], [2.0, 0.0, 0.1], [0.25, 0.0, -0.05], [0.0, 0.0, 5.0]])
    assert inside.tolist() == [True, False, False, False]


def test_bounds_and_reach_are_physically_plausible() -> None:
    lower, upper = WORKSPACE.bounds()
    assert lower[2] >= -1e-12  # nothing below the table top
    assert upper[2] < 0.6
    assert np.all(upper - lower > 0.3)
    reach = WORKSPACE.horizontal_reach(0.1)
    assert reach is not None
    nearest, farthest = reach
    assert 0.0 <= nearest < farthest < 0.55  # the SO-101 reaches about half a metre
    assert WORKSPACE.horizontal_reach(-1.0) is None
    assert WORKSPACE.horizontal_reach(5.0) is None


def test_min_height_drops_low_points() -> None:
    high = reachability_map(CHAIN, samples=20_000, voxel_size=0.02, seed=3, min_height=0.2)
    assert high.bounds()[0][2] >= 0.2 - 0.02
    assert high.kept < WORKSPACE.kept
    assert high.horizontal_reach(0.2 + high.voxel_size / 2) is not None


def test_empty_layer_reports_no_reach() -> None:
    counts = np.zeros((2, 2, 3), dtype=np.int64)
    counts[0, 0, 0] = counts[1, 1, 2] = 1
    sparse = ReachabilityMap(
        origin=np.zeros(3),
        voxel_size=0.1,
        counts=counts,
        base=np.zeros(3),
        samples=2,
        kept=2,
        seed=0,
        min_height=0.0,
    )
    assert sparse.horizontal_reach(0.15) is None
    assert sparse.horizontal_reach(0.05) == pytest.approx((np.hypot(0.05, 0.05), np.hypot(0.05, 0.05)))
    with pytest.raises(ValueError, match="empty"):
        ReachabilityMap(
            origin=np.zeros(3),
            voxel_size=0.1,
            counts=np.zeros((1, 1, 1), dtype=np.int64),
            base=np.zeros(3),
            samples=1,
            kept=0,
            seed=0,
            min_height=0.0,
        ).bounds()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"samples": 0}, "`samples` must be a positive"),
        ({"voxel_size": -0.01}, "`voxel_size` must be between 0.001 and 0.1 m"),
        ({"voxel_size": float("nan")}, "`voxel_size` must be between"),
        ({"voxel_size": 1e-5}, "`voxel_size` must be between"),
        ({"voxel_size": 5.0}, "`voxel_size` must be between"),
        ({"min_height": float("inf")}, "`min_height` must be a finite"),
        ({"min_height": 2.0}, "cannot reach that high"),
    ],
)
def test_invalid_map_arguments_are_explained(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        reachability_map(CHAIN, **{"samples": 1000, **kwargs})  # type: ignore[arg-type]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    path = WORKSPACE.save(tmp_path / "workspace.npz")
    loaded = ReachabilityMap.load(path)
    np.testing.assert_array_equal(loaded.counts, WORKSPACE.counts)
    np.testing.assert_array_equal(loaded.origin, WORKSPACE.origin)
    np.testing.assert_array_equal(loaded.base, WORKSPACE.base)
    assert (loaded.voxel_size, loaded.samples, loaded.kept, loaded.seed, loaded.min_height) == (
        WORKSPACE.voxel_size,
        WORKSPACE.samples,
        WORKSPACE.kept,
        WORKSPACE.seed,
        WORKSPACE.min_height,
    )


def test_load_refuses_other_files(tmp_path: Path) -> None:
    other = tmp_path / "other.npz"
    np.savez(other, counts=np.zeros(3))
    with pytest.raises(ValueError, match=r"not a reachability map.*Regenerate it"):
        ReachabilityMap.load(other)
    future = tmp_path / "future.npz"
    np.savez(future, format_version=np.int64(99))
    with pytest.raises(ValueError, match="format 99"):
        ReachabilityMap.load(future)


# --- reachable targets ---------------------------------------------------------------------------------


def test_sampled_targets_are_reachable_by_construction() -> None:
    targets = sample_reachable_targets(CHAIN, 300, np.random.default_rng(1), min_height=0.05)
    assert len(targets) == 300
    assert targets.q.shape == (300, 5)
    assert np.all(targets.positions[:, 2] >= 0.05)
    assert all(CHAIN.within_limits(q) for q in targets.q)
    for q, position, rotation in zip(
        targets.q[:20], targets.positions[:20], targets.rotations[:20], strict=True
    ):
        pose = CHAIN.fk(q)
        np.testing.assert_allclose(pose.position, position, atol=1e-12)
        np.testing.assert_allclose(pose.rotation, rotation, atol=1e-12)
    again = sample_reachable_targets(CHAIN, 300, np.random.default_rng(1), min_height=0.05)
    np.testing.assert_array_equal(again.q, targets.q)


def test_sampled_targets_edge_cases() -> None:
    assert len(sample_reachable_targets(CHAIN, 0, np.random.default_rng(0))) == 0
    with pytest.raises(ValueError, match="zero or more"):
        sample_reachable_targets(CHAIN, -1, np.random.default_rng(0))
    with pytest.raises(ValueError, match="Lower `min_height`"):
        sample_reachable_targets(CHAIN, 5, np.random.default_rng(0), min_height=1.0)


# --- the command-line tool -----------------------------------------------------------------------------


def test_summary_is_plain_narrow_text() -> None:
    lines = summary(WORKSPACE, CHAIN.site)
    assert lines[0] == "Workspace of the tool-centre point (gripperframe)"
    assert all(len(line) <= 72 for line in lines)
    assert not any(ANSI.search(line) for line in lines)
    text = "\n".join(lines)
    assert "40,000" in text
    assert "\N{MINUS SIGN}" in text  # negative extents use a real minus sign
    assert "-0." not in text


def test_main_prints_the_summary_and_saves_the_map(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    out = tmp_path / "map.npz"
    code = main(["--samples", "5000", "--voxel-size", "0.03", "--seed", "1", "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 0
    assert "Reachable volume" in captured.out
    assert "Horizontal reach from the base" in captured.out
    assert f"Saved the map to {out}" in captured.out
    assert not ANSI.search(captured.out)
    assert captured.err == ""
    assert ReachabilityMap.load(out).samples == 5000


def test_main_explains_invalid_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--samples", "100", "--min-height", "3"])
    captured = capsys.readouterr()
    assert code == 2
    assert "usage: python -m benchtop_sim.reachability" in captured.err
    assert "python -m benchtop_sim.reachability: error: No sampled tool position" in captured.err
    assert "Lower `--min-height`" in captured.err  # parameter names become the flags the user typed
    assert captured.out == ""


def test_occupied_grid_and_summary_rows_without_reach() -> None:
    high = reachability_map(CHAIN, samples=20_000, voxel_size=0.02, seed=3, min_height=0.2)
    assert high.occupied.dtype == bool
    assert int(high.occupied.sum()) == int(np.count_nonzero(high.counts))
    rows = summary(high, CHAIN.site)
    assert any(line.split()[:3] == ["0.000", "none", "none"] for line in rows)  # nothing at table height


def test_voxelise_keeps_points_that_round_below_the_origin() -> None:
    """Regression (S17 review): `floor(m / v) * v` can exceed `m`, which made the lowest point cell -1."""
    low = np.nextafter(-0.48, -1.0)
    origin, counts = voxelise(np.array([[low, 0.0, 0.0], [0.1, 0.05, 0.02]]), 0.01)
    assert int(counts.sum()) == 2
    assert counts[0, 0, 0] == 1
    assert origin[0] <= -0.48 + 1e-12


def test_voxelise_refuses_huge_grids() -> None:
    with pytest.raises(ValueError, match="more than 50,000,000"):
        voxelise(np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]]), 0.001)
    assert MAX_CELLS == 50_000_000


def test_load_refuses_damaged_maps(tmp_path: Path) -> None:
    fields: dict[str, Any] = {
        "format_version": np.int64(1),
        "origin": np.zeros(3),
        "voxel_size": np.float64(0.01),
        "counts": np.zeros((2, 2, 2), dtype=np.int64),
        "base": np.zeros(3),
        "samples": np.int64(1),
        "kept": np.int64(0),
        "seed": np.int64(0),
        "min_height": np.float64(0.0),
    }
    missing = tmp_path / "missing.npz"
    np.savez(missing, **{k: v for k, v in fields.items() if k != "counts"})
    with pytest.raises(ValueError, match=r"damaged reachability map.*Regenerate"):
        ReachabilityMap.load(missing)
    flat = tmp_path / "flat.npz"
    np.savez(flat, **{**fields, "counts": np.zeros(8, dtype=np.int64), "voxel_size": np.float64(-1.0)})
    with pytest.raises(ValueError, match=r"3-D grid.*`voxel_size` must be positive"):
        ReachabilityMap.load(flat)
    objects = tmp_path / "objects.npz"
    np.savez(objects, **{**fields, "counts": np.array([{"a": 1}], dtype=object)})
    with pytest.raises(ValueError, match="damaged reachability map"):
        ReachabilityMap.load(objects)  # never unpickled: allow_pickle=False


def test_main_refuses_an_out_path_in_a_missing_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--samples", "100", "--out", str(tmp_path / "nope" / "map.npz")])
    captured = capsys.readouterr()
    assert code == 2
    assert "does not exist; create it with `mkdir -p" in captured.err
    assert captured.out == ""  # refused before any sampling


def test_main_falls_back_to_ascii_on_narrow_encodings(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    assert main(["--samples", "5000", "--voxel-size", "0.03"]) == 0
    stream.flush()
    text = buffer.getvalue().decode("cp1252")
    assert "z >= 0.000 m" in text
    assert "\N{MINUS SIGN}" not in text
    assert "-0." in text  # ASCII minus for negative extents


def test_main_refuses_a_directory_as_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--samples", "100", "--out", str(tmp_path)]) == 2
    assert "is a directory; give a file name such as" in capsys.readouterr().err


def test_load_refuses_inconsistent_sample_counts(tmp_path: Path) -> None:
    bad = tmp_path / "bad.npz"
    WORKSPACE.save(bad)
    with np.load(bad) as data:
        fields = {key: data[key] for key in data.files}
    np.savez(bad, **{**fields, "samples": np.int64(0)})
    with pytest.raises(ValueError, match="`samples` must be at least 1"):
        ReachabilityMap.load(bad)
    np.savez(bad, **{**fields, "format_version": np.zeros(3)})
    with pytest.raises(ValueError, match="format None"):
        ReachabilityMap.load(bad)


def test_python_dash_m_runs_the_command() -> None:
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "benchtop_sim.reachability", "--samples", "2000", "--voxel-size", "0.05"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "NO_COLOR": "1", "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("Workspace of the tool-centre point (gripperframe)")
    assert not ANSI.search(result.stdout)
