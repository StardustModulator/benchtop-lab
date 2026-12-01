# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Feature matching between two grayscale images, to measure how far a camera moved (D13).

The steps are the classic ones, in plain NumPy: Shi–Tomasi corners, normalised 11×11 patches as descriptors,
mutual-nearest-neighbour matching with a ratio test, and a RANSAC fit of a similarity transform (shift,
rotation and zoom) that keeps only the matches the background agrees on, so a moving arm or object does not
pull the estimate. Patches are not rotation invariant, which is fine for the few degrees a bumped camera
turns.
"""

import cmath
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

__all__ = ["SimilarityFit", "corners", "frame_points", "match_images"]

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]

_PATCH: Final = 5  # patch radius: 11×11 descriptors
_NMS: Final = 3  # non-maximum suppression radius: 7×7
_TENSOR: Final = 2  # structure-tensor window radius: 5×5
_MIN_RESPONSE: Final = 0.01  # corners weaker than this fraction of the strongest are dropped
_MIN_NCC: Final = 0.7
_RATIO: Final = 0.85
_ITERATIONS: Final = 400
_INLIER_PX: Final = 1.5
_SCALE_RANGE: Final = (0.8, 1.25)
_PAIR: Final = 2  # points that fix a similarity transform
_GRID: Final = 4  # cells per side of the grid that `SimilarityFit.spread` counts
_IMAGE_DIMS: Final = 2


@dataclass(frozen=True, slots=True)
class SimilarityFit:
    """A similarity transform `q = a·p + b` (points as complex numbers `x + iy`) from one image to another.

    Attributes:
        a: Rotation and zoom: `|a|` is the zoom factor, `arg(a)` the rotation in radians.
        b: Shift, in pixels.
        inliers: Matches the transform explains to within 1.5 pixels.
        matches: Candidate matches it was fitted to.
        spread: Share of the cells of a 4 × 4 grid over the reference image that hold at least one inlier:
            near 1 when the whole background agrees, small when the agreeing features sit on one object
            (which may have moved while the camera did not).
    """

    a: complex
    b: complex
    inliers: int
    matches: int
    spread: float = 1.0

    @property
    def rotation_deg(self) -> float:
        """Rotation in degrees (counter-clockwise in image coordinates, where y points down)."""
        return math.degrees(cmath.phase(self.a))

    @property
    def scale(self) -> float:
        """Zoom factor (1 for none)."""
        return abs(self.a)

    def apply(self, points: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
        """Map points (complex `x + iy`) through the transform."""
        return self.a * points + self.b


def frame_points(height: int, width: int) -> npt.NDArray[np.complex128]:
    """The four corners and the centre of an image, as complex `x + iy` pixel coordinates."""
    xs = np.array([0.0, width - 1.0, 0.0, width - 1.0, (width - 1.0) / 2])
    ys = np.array([0.0, 0.0, height - 1.0, height - 1.0, (height - 1.0) / 2])
    return xs + 1j * ys


def _box(image: FloatArray, radius: int) -> FloatArray:
    """Mean over a (2·radius+1)² window, with the edges repeated."""
    size = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    integral = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    total = (
        integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    )
    return np.asarray(total / (size * size), np.float64)


def corners(image: npt.NDArray[np.generic], max_corners: int = 300) -> IntArray:
    """Find strong, well-separated corners (Shi–Tomasi minimum eigenvalue) away from the border.

    Args:
        image: Grayscale image.
        max_corners: Keep at most this many, strongest first.

    Returns:
        `(n, 2)` array of `(row, column)` positions.
    """
    luma = np.asarray(image, np.float64)
    margin = _PATCH + 2
    if luma.shape[0] <= 2 * margin or luma.shape[1] <= 2 * margin:
        return np.zeros((0, 2), np.int64)
    gy, gx = np.gradient(luma)
    xx, yy, xy = _box(gx * gx, _TENSOR), _box(gy * gy, _TENSOR), _box(gx * gy, _TENSOR)
    response = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy**2)
    strongest = float(response.max())
    if strongest <= 0:
        return np.zeros((0, 2), np.int64)
    padded = np.pad(response, _NMS, mode="constant", constant_values=-np.inf)
    local_max = sliding_window_view(padded, (2 * _NMS + 1, 2 * _NMS + 1)).max(axis=(2, 3))
    keep = (response >= local_max) & (response > _MIN_RESPONSE * strongest)
    keep[:margin] = keep[-margin:] = False
    keep[:, :margin] = keep[:, -margin:] = False
    rows, cols = np.nonzero(keep)
    order = np.argsort(-response[rows, cols], kind="stable")[:max_corners]
    return np.stack([rows[order], cols[order]], axis=1).astype(np.int64)


def _descriptors(image: FloatArray, points: IntArray) -> tuple[FloatArray, IntArray]:
    """Zero-mean, unit-norm patches around the points; flat patches are dropped."""
    if not len(points):
        return np.zeros((0, (2 * _PATCH + 1) ** 2)), points
    smooth = _box(image, 1)
    windows = sliding_window_view(smooth, (2 * _PATCH + 1, 2 * _PATCH + 1))
    patches = windows[points[:, 0] - _PATCH, points[:, 1] - _PATCH].reshape(len(points), -1)
    patches = patches - patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1)
    textured = norms > 1e-3 * patches.shape[1]
    return patches[textured] / norms[textured, None], points[textured]


def _candidates(first: FloatArray, second: FloatArray) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Mutual nearest neighbours that pass the correlation floor and the ratio test."""
    if len(first) < _PAIR or len(second) < _PAIR:
        empty = np.zeros(0, np.intp)
        return empty, empty
    ncc = first @ second.T
    best = np.argmax(ncc, axis=1)
    back = np.argmax(ncc, axis=0)
    mutual = back[best] == np.arange(len(first))
    top2 = -np.partition(-ncc, 1, axis=1)[:, :2]
    distance = np.sqrt(np.maximum(2.0 - 2.0 * top2, 0.0))
    distinct = distance[:, 0] < _RATIO * distance[:, 1]
    good = mutual & distinct & (top2[:, 0] >= _MIN_NCC)
    rows = np.flatnonzero(good)
    return rows, best[rows]


def _spread(points: npt.NDArray[np.complex128], height: int, width: int) -> float:
    """Share of the cells of a `_GRID` × `_GRID` grid over the image that hold at least one of `points`."""
    if not len(points):
        return 0.0
    cols = np.clip((points.real / width * _GRID).astype(int), 0, _GRID - 1)
    rows = np.clip((points.imag / height * _GRID).astype(int), 0, _GRID - 1)
    return len(set(zip(rows.tolist(), cols.tolist(), strict=True))) / _GRID**2


def _fit(p: npt.NDArray[np.complex128], q: npt.NDArray[np.complex128]) -> tuple[complex, complex]:
    """Least-squares similarity `q ≈ a·p + b`."""
    p_mean, q_mean = p.mean(), q.mean()
    dp = p - p_mean
    denominator = float(np.sum(np.abs(dp) ** 2))
    a = complex(np.sum((q - q_mean) * np.conj(dp)) / denominator) if denominator > 0 else 1.0 + 0j
    return a, complex(q_mean - a * p_mean)


def match_images(
    reference: npt.NDArray[np.generic], image: npt.NDArray[np.generic], *, seed: int = 0
) -> SimilarityFit | None:
    """Estimate the similarity transform that maps `reference` onto `image`.

    Args:
        reference: Grayscale reference image.
        image: Grayscale image of the same scene, the same size.
        seed: Seed of the RANSAC sampler (the result is reproducible for a given seed).

    Returns:
        The best transform, or `None` when fewer than two candidate matches exist.

    Raises:
        ValueError: If the images differ in size or are not 2-D.
    """
    first, second = np.asarray(reference, np.float64), np.asarray(image, np.float64)
    if first.ndim != _IMAGE_DIMS or first.shape != second.shape:
        raise ValueError(f"images must be 2-D and the same size, got {first.shape} and {second.shape}")
    desc_a, pts_a = _descriptors(first, corners(first))
    desc_b, pts_b = _descriptors(second, corners(second))
    rows, cols = _candidates(desc_a, desc_b)
    if len(rows) < _PAIR:
        return None
    p = pts_a[rows, 1] + 1j * pts_a[rows, 0]
    q = pts_b[cols, 1] + 1j * pts_b[cols, 0]
    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(len(p), bool)
    for _ in range(_ITERATIONS):
        i, j = rng.choice(len(p), 2, replace=False)
        if p[i] == p[j]:
            continue
        a = (q[i] - q[j]) / (p[i] - p[j])
        if not _SCALE_RANGE[0] <= abs(a) <= _SCALE_RANGE[1]:
            continue
        inliers = np.abs(a * p + (q[i] - a * p[i]) - q) <= _INLIER_PX
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    height, width = first.shape
    if best_inliers.sum() < _PAIR:
        a, b = _fit(p, q)
        spread = _spread(p[best_inliers], height, width)
        return SimilarityFit(a=a, b=b, inliers=int(best_inliers.sum()), matches=len(p), spread=spread)
    a, b = _fit(p[best_inliers], q[best_inliers])
    refined = np.abs(a * p + b - q) <= _INLIER_PX
    if refined.sum() >= best_inliers.sum():
        a, b = _fit(p[refined], q[refined])
        best_inliers = refined
    spread = _spread(p[best_inliers], height, width)
    return SimilarityFit(a=a, b=b, inliers=int(best_inliers.sum()), matches=len(p), spread=spread)
