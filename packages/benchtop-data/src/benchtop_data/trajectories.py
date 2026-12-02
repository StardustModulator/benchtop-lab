# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Comparing whole trajectories: resampling, dynamic time warping and well-separated groups (D10).

Two demonstrations of the same strategy can differ in speed and in where along the way they hurry, so they are
compared after *dynamic time warping* (DTW): each trajectory is first resampled to the same number of points
over its own duration, then the points are matched in the order that makes the two paths closest, within a
band around the diagonal (Sakoe and Chiba, 1978). The distance is the summed point-to-point distance along
that matching, divided by the number of points: roughly how far apart the two paths are at a typical moment.

Groups are the connected pieces left when every pair of episodes further apart than a threshold is unlinked
(single linkage), found from the minimum spanning tree. Strategies that differ produce pieces separated by a
gap much wider than the distance between neighbouring episodes; a continuum of variations (different object
positions, different start poses) does not.

Everything here is pure NumPy, vectorised over pairs of episodes rather than compiled, so no extra dependency
is needed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "DistanceGroups",
    "dtw_distances",
    "groups_at",
    "minimum_spanning_tree",
    "nearest_neighbour_distances",
    "path_shape",
    "resample",
]

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]

_PAIRS_PER_CHUNK: Final = 8192


def resample(values: FloatArray, points: int) -> FloatArray:
    """Resample a trajectory to `points` rows evenly spaced over its duration (linear interpolation).

    Args:
        values: `(frames, components)` array with at least one row; rows are evenly spaced in time.
        points: Number of rows to return (at least 2).

    Returns:
        A `(points, components)` array whose first and last rows are the trajectory's first and last rows.

    Example:
        >>> resample(np.array([[0.0], [10.0]]), 3).ravel().tolist()
        [0.0, 5.0, 10.0]
    """
    frames = len(values)
    if frames == 1:
        return np.repeat(values, points, axis=0)
    source = np.linspace(0.0, 1.0, frames)
    target = np.linspace(0.0, 1.0, points)
    return np.stack([np.interp(target, source, values[:, k]) for k in range(values.shape[1])], axis=1)


def path_shape(path: FloatArray) -> FloatArray:
    """A path minus the straight line from its first to its last point (evenly spaced in time).

    What remains is how the path bends on the way, not where it starts or ends: two reaches to different
    targets along straight lines both become zero, a reach that swings out to one side does not.

    Args:
        path: `(points, components)` array with at least two rows, e.g. from `resample`.

    Returns:
        An array of the same shape whose first and last rows are zero.

    Example:
        >>> path_shape(np.array([[0.0], [3.0], [2.0]])).ravel().tolist()
        [0.0, 2.0, 0.0]
    """
    progress = np.linspace(0.0, 1.0, len(path))[:, None]
    shape: FloatArray = path - (path[0] + progress * (path[-1] - path[0]))
    return shape


def _dtw_pairs(first: FloatArray, second: FloatArray, band: int) -> FloatArray:
    """DTW cost of each pair `(first[p], second[p])`, vectorised over pairs; `(pairs, points, components)`."""
    pairs, points, _ = first.shape
    previous = np.full((pairs, points + 1), np.inf)
    previous[:, 0] = 0.0  # column 0 stands for "before the first point": only the start may come from it
    for i in range(points):
        low, high = max(0, i - band), min(points, i + band + 1)
        cost = np.sqrt(((first[:, i, None, :] - second[:, low:high]) ** 2).sum(axis=2))
        current = np.full((pairs, points + 1), np.inf)
        for j in range(low, high):
            best = np.minimum(np.minimum(previous[:, j], previous[:, j + 1]), current[:, j])
            current[:, j + 1] = cost[:, j - low] + best
        previous = current
    result: FloatArray = previous[:, points] / points
    return result


def dtw_distances(trajectories: FloatArray, band: int) -> FloatArray:
    """DTW distance between every pair of equally long trajectories.

    Args:
        trajectories: `(episodes, points, components)` array, e.g. from `resample`.
        band: Largest allowed shift between matched points, in points (the Sakoe–Chiba band); 0 compares
            point `i` with point `i` only.

    Returns:
        A symmetric `(episodes, episodes)` matrix with zeros on the diagonal. Each entry is the summed
        Euclidean distance between matched points along the best matching, divided by the number of points,
        so it is in the components' units and never more than their mean point-by-point distance.

    Example:
        >>> paths = np.array([[[0.0], [0.0], [1.0]], [[0.0], [1.0], [1.0]], [[2.0], [2.0], [2.0]]])
        >>> dtw_distances(paths, band=1).round(3).tolist()
        [[0.0, 0.0, 1.667], [0.0, 0.0, 1.333], [1.667, 1.333, 0.0]]

        The first two paths are the same step taken at different moments, so warping makes them equal.
    """
    count = len(trajectories)
    distances = np.zeros((count, count))
    rows, cols = np.triu_indices(count, k=1)
    for start in range(0, len(rows), _PAIRS_PER_CHUNK):
        r = rows[start : start + _PAIRS_PER_CHUNK]
        c = cols[start : start + _PAIRS_PER_CHUNK]
        distances[r, c] = _dtw_pairs(trajectories[r], trajectories[c], band)
    distances += distances.T
    return distances


def minimum_spanning_tree(distances: FloatArray) -> list[tuple[int, int, float]]:
    """The minimum spanning tree of a complete graph (Prim's algorithm, `O(n²)`).

    Args:
        distances: Symmetric `(n, n)` matrix of finite distances.

    Returns:
        `n − 1` edges `(a, b, length)`, in the order they were added.
    """
    count = len(distances)
    if count < 2:  # noqa: PLR2004
        return []
    inside = np.zeros(count, dtype=bool)
    inside[0] = True
    best = distances[0].astype(np.float64).copy()
    parent = np.zeros(count, dtype=np.int64)
    edges: list[tuple[int, int, float]] = []
    for _ in range(count - 1):
        candidates = np.where(inside, np.inf, best)
        node = int(np.argmin(candidates))
        edges.append((int(parent[node]), node, float(best[node])))
        inside[node] = True
        closer = ~inside & (distances[node] < best)
        best[closer] = distances[node][closer]
        parent[closer] = node
    return edges


def nearest_neighbour_distances(distances: FloatArray) -> FloatArray:
    """Each item's distance to its nearest other item (`inf` when there is only one item)."""
    masked = distances + np.diag(np.full(len(distances), np.inf))
    nearest: FloatArray = masked.min(axis=1) if len(distances) else np.zeros(0)
    return nearest


@dataclass(frozen=True, slots=True)
class DistanceGroups:
    """Items split into groups that no link of at most `threshold` joins (single linkage).

    Attributes:
        threshold: The longest link allowed inside a group.
        labels: Group number of each item; groups are numbered from the largest (0) down, ties by first item.
        sizes: Number of items in each group, largest first.
    """

    threshold: float
    labels: IntArray
    sizes: tuple[int, ...]

    def members(self, group: int) -> list[int]:
        """Indices of the items in a group, ascending."""
        return [int(i) for i in np.flatnonzero(self.labels == group)]


def groups_at(edges: Sequence[tuple[int, int, float]], count: int, threshold: float) -> DistanceGroups:
    """Split items into the pieces joined by minimum-spanning-tree edges no longer than `threshold`.

    Args:
        edges: The minimum spanning tree (`minimum_spanning_tree`).
        count: Number of items.
        threshold: The longest edge kept.

    Returns:
        The groups.

    Example:
        >>> d = np.array(
        ...     [[0.0, 1.0, 9.0, 9.5], [1.0, 0.0, 8.0, 9.0], [9.0, 8.0, 0.0, 1.0], [9.5, 9.0, 1.0, 0.0]]
        ... )
        >>> groups = groups_at(minimum_spanning_tree(d), 4, threshold=2.0)
        >>> groups.sizes, groups.members(0), groups.members(1)
        ((2, 2), [0, 1], [2, 3])
    """
    root = list(range(count))

    def find(item: int) -> int:
        while root[item] != item:
            root[item] = root[root[item]]
            item = root[item]
        return item

    for a, b, length in edges:
        if length <= threshold:
            root[find(a)] = find(b)
    tops = [find(i) for i in range(count)]
    pieces: dict[int, list[int]] = {}
    for item, top in enumerate(tops):
        pieces.setdefault(top, []).append(item)
    ordered = sorted(pieces.values(), key=lambda members: (-len(members), members[0]))
    labels = np.zeros(count, dtype=np.int64)
    for number, members in enumerate(ordered):
        labels[members] = number
    return DistanceGroups(threshold=threshold, labels=labels, sizes=tuple(len(m) for m in ordered))
