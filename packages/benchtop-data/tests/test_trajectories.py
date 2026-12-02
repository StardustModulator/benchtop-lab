# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Resampling, path shapes, DTW and single-linkage groups agree with plain reference implementations."""

import itertools

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_data.trajectories import (
    dtw_distances,
    groups_at,
    minimum_spanning_tree,
    nearest_neighbour_distances,
    path_shape,
    resample,
)


def _reference_dtw(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], band: int) -> float:
    """Textbook DTW with a Sakoe–Chiba band, cell by cell."""
    n = len(a)
    table = np.full((n + 1, n + 1), np.inf)
    table[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            cost = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            table[i, j] = cost + min(table[i - 1, j - 1], table[i - 1, j], table[i, j - 1])
    return float(table[n, n]) / n


def test_resample_keeps_the_ends_and_interpolates() -> None:
    values = np.array([[0.0, 10.0], [4.0, 10.0], [8.0, 0.0]])
    out = resample(values, 5)
    assert out.shape == (5, 2)
    assert out[0].tolist() == [0.0, 10.0]
    assert out[-1].tolist() == [8.0, 0.0]
    assert out[:, 0].tolist() == pytest.approx([0.0, 2.0, 4.0, 6.0, 8.0])


def test_resample_of_a_single_frame_repeats_it() -> None:
    assert resample(np.array([[3.0, 4.0]]), 4).tolist() == [[3.0, 4.0]] * 4


def test_path_shape_removes_where_a_straight_path_starts_and_ends() -> None:
    straight = np.linspace([0.0, 5.0], [10.0, -5.0], 9).astype(np.float64)
    assert np.allclose(path_shape(straight), 0.0)
    bent = straight.copy()
    bent[4, 0] += 3.0
    shape = path_shape(bent)
    assert shape[4, 0] == pytest.approx(3.0)
    assert np.allclose(np.delete(shape, 4, axis=0), 0.0)


def test_dtw_matches_the_reference_for_random_paths_and_bands() -> None:
    rng = np.random.default_rng(3)
    paths = rng.normal(size=(6, 12, 3))
    for band in (0, 2, 11):
        got = dtw_distances(paths, band=band)
        for i, j in itertools.combinations(range(6), 2):
            assert got[i, j] == pytest.approx(_reference_dtw(paths[i], paths[j], band))
            assert got[j, i] == got[i, j]
        assert np.all(np.diag(got) == 0.0)


def test_band_zero_is_the_mean_point_by_point_distance() -> None:
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(2, 10, 2))
    expected = float(np.linalg.norm(a - b, axis=1).mean())
    assert dtw_distances(np.stack([a, b]), band=0)[0, 1] == pytest.approx(expected)


def test_warping_absorbs_a_shift_in_timing() -> None:
    t = np.linspace(0.0, 1.0, 40)
    early = np.clip((t - 0.3) * 5, 0, 1)[:, None]
    late = np.clip((t - 0.4) * 5, 0, 1)[:, None]
    unwarped, warped = (dtw_distances(np.stack([early, late]), band=b)[0, 1] for b in (0, 8))
    assert unwarped > 0.05
    assert warped < unwarped / 10


def test_dtw_handles_more_pairs_than_one_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchtop_data.trajectories as module

    rng = np.random.default_rng(5)
    paths = rng.normal(size=(9, 8, 2))
    whole = dtw_distances(paths, band=2)
    monkeypatch.setattr(module, "_PAIRS_PER_CHUNK", 5)
    assert np.array_equal(dtw_distances(paths, band=2), whole)


def test_minimum_spanning_tree_has_the_least_total_length() -> None:
    rng = np.random.default_rng(6)
    points = rng.normal(size=(6, 2))
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    edges = minimum_spanning_tree(distances)
    assert len(edges) == 5
    nodes = {a for a, _, _ in edges} | {b for _, b, _ in edges}
    assert nodes == set(range(6))
    pairs = list(itertools.combinations(range(6), 2))
    best = np.inf
    for subset in itertools.combinations(pairs, 5):  # brute force over every 5-edge set that spans the points
        root = list(range(6))

        def find(x: int, root: list[int] = root) -> int:
            while root[x] != x:
                x = root[x]
            return x

        merged = 0
        for a, b in subset:
            ra, rb = find(a), find(b)
            if ra != rb:
                root[ra] = rb
                merged += 1
        if merged == 5:
            best = min(best, sum(distances[a, b] for a, b in subset))
    assert sum(length for _, _, length in edges) == pytest.approx(best)


def test_minimum_spanning_tree_of_one_item_is_empty() -> None:
    assert minimum_spanning_tree(np.zeros((1, 1))) == []
    assert nearest_neighbour_distances(np.zeros((1, 1))).tolist() == [np.inf]


def test_groups_split_at_the_threshold_and_are_ordered_by_size() -> None:
    positions = np.array([0.0, 0.1, 0.2, 5.0, 5.1, 9.0])
    distances = np.abs(positions[:, None] - positions[None])
    edges = minimum_spanning_tree(distances)
    groups = groups_at(edges, 6, threshold=1.0)
    assert groups.sizes == (3, 2, 1)
    assert [groups.members(k) for k in range(3)] == [[0, 1, 2], [3, 4], [5]]
    assert groups_at(edges, 6, threshold=10.0).sizes == (6,)
    assert groups_at(edges, 6, threshold=0.05).sizes == (1,) * 6
    assert groups.labels.tolist() == [0, 0, 0, 1, 1, 2]


def test_nearest_neighbour_distances() -> None:
    positions = np.array([0.0, 1.0, 3.0])
    distances = np.abs(positions[:, None] - positions[None])
    assert nearest_neighbour_distances(distances).tolist() == [1.0, 1.0, 2.0]
