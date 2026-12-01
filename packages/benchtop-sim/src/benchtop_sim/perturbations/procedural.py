# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Procedural textures, generated from a seed when a scene variant is built (no image files).

`pattern` returns a seamlessly tileable greyscale image in `[0, 1]`; `pattern_rgb` turns it into the
`uint8` RGB data of a MuJoCo texture whose brightness varies by at most `contrast`. Colour comes from the
material (or the geom), which multiplies the texture when MuJoCo renders it, so one pattern can dress
many colours. Every pattern is a pure function of its arguments: the same kind, size and seed always give
the same pixels.
"""

from __future__ import annotations

import math
from typing import Final, Literal, get_args

import numpy as np
import numpy.typing as npt

__all__ = ["PATTERNS", "PatternKind", "pattern", "pattern_rgb"]

PatternKind = Literal["noise", "wood", "marble", "checker", "stripes", "speckle", "weave"]
PATTERNS: Final[tuple[PatternKind, ...]] = get_args(PatternKind)
"""Every pattern `pattern` can draw."""

FloatImage = npt.NDArray[np.float64]


def pattern(kind: PatternKind, size: int, rng: np.random.Generator) -> FloatImage:
    """Draw a tileable `(size, size)` greyscale pattern with values in `[0, 1]`.

    Args:
        kind: `noise` (fractal value noise), `wood` (warped grain lines), `marble` (warped diagonal veins),
            `checker`, `stripes`, `speckle` (terrazzo-like dots) or `weave` (basket weave).
        size: Width and height in pixels (at least 8).
        rng: Source of the pattern's randomness.

    Returns:
        A `float64` image; opposite edges match, so it tiles without seams.

    Raises:
        ValueError: If `kind` is unknown or `size` is below 8.

    Examples:
        >>> img = pattern("wood", 64, np.random.default_rng(0))
        >>> img.shape, bool(img.min() >= 0.0 and img.max() <= 1.0)
        ((64, 64), True)
    """
    if kind not in PATTERNS:
        raise ValueError(f"Unknown texture pattern {kind!r}; use one of {list(PATTERNS)}.")
    value: object = size  # checked at run time too: callers may pass anything
    if isinstance(value, bool) or not isinstance(value, int) or value < 8:  # noqa: PLR2004
        raise ValueError(f"A texture needs an integer size of at least 8 pixels, got {size!r}.")
    u = np.arange(size, dtype=np.float64) / size  # one period across the image, so patterns tile
    x, y = np.meshgrid(u, u, indexing="xy")
    if kind == "noise":
        image = _fbm(size, rng, cells=4)
    elif kind == "wood":
        lines = int(rng.integers(6, 12))
        image = (0.5 + 0.5 * np.sin(2 * math.pi * (lines * y + 1.2 * _fbm(size, rng, cells=3)))) ** 2
    elif kind == "marble":
        veins = int(rng.integers(2, 5))
        image = 1.0 - np.abs(np.sin(math.pi * (veins * (x + y) + 2.5 * _fbm(size, rng, cells=4))))
    elif kind == "checker":
        tiles = int(rng.choice([4, 6, 8]))
        image = ((np.floor(x * tiles) + np.floor(y * tiles)) % 2).astype(np.float64)
    elif kind == "stripes":
        image = _stripes(x, y, rng)
    elif kind == "speckle":
        image = _speckle(x, y, rng)
    else:
        image = _weave(x, y, rng)
    return _normalised(image)


def pattern_rgb(image: FloatImage, contrast: float) -> npt.NDArray[np.uint8]:
    """Turn a `[0, 1]` pattern into grey `uint8` RGB texture data whose brightness spans `contrast`.

    The brightest pixels are white (they show the material's colour unchanged); the darkest are
    `1 − contrast` of it.

    Args:
        image: A pattern from `pattern`.
        contrast: How much darker the darkest pixels are, in `[0, 1]`.

    Returns:
        An `(H, W, 3)` `uint8` array.

    Raises:
        ValueError: If `contrast` is outside `[0, 1]`.
    """
    if not 0.0 <= contrast <= 1.0:
        raise ValueError(f"Texture contrast must be in [0, 1], got {contrast!r}.")
    grey = np.rint(255.0 * (1.0 - contrast * (1.0 - np.clip(image, 0.0, 1.0)))).astype(np.uint8)
    return np.repeat(grey[:, :, None], 3, axis=2)


def _normalised(image: FloatImage) -> FloatImage:
    low, high = float(image.min()), float(image.max())
    if high - low < 1e-12:  # noqa: PLR2004
        return np.zeros_like(image)
    return (image - low) / (high - low)


def _value_noise(size: int, cells: int, rng: np.random.Generator) -> FloatImage:
    """Smooth periodic noise: random values on a `cells x cells` lattice, smoothstep-interpolated."""
    lattice = rng.random((cells, cells))
    t = np.arange(size, dtype=np.float64) * cells / size
    i0 = np.floor(t).astype(np.intp)
    i1 = (i0 + 1) % cells
    f = t - i0
    f = f * f * (3.0 - 2.0 * f)
    rows0 = lattice[i0][:, i0] * (1 - f)[None, :] + lattice[i0][:, i1] * f[None, :]
    rows1 = lattice[i1][:, i0] * (1 - f)[None, :] + lattice[i1][:, i1] * f[None, :]
    return np.asarray(rows0 * (1 - f)[:, None] + rows1 * f[:, None], dtype=np.float64)


def _fbm(size: int, rng: np.random.Generator, cells: int, octaves: int = 4) -> FloatImage:
    """Fractal sum of value noise, each octave twice as fine and half as strong."""
    total = np.zeros((size, size))
    for octave in range(octaves):
        total += 0.5**octave * _value_noise(size, cells * 2**octave, rng)
    return _normalised(total)


def _stripes(x: FloatImage, y: FloatImage, rng: np.random.Generator) -> FloatImage:
    count = int(rng.integers(4, 10))
    direction = int(rng.integers(0, 3))
    coordinate = x if direction == 0 else y if direction == 1 else (x + y)
    duty = float(rng.uniform(0.35, 0.65))
    return ((coordinate * count) % 1.0 < duty).astype(np.float64)


def _speckle(x: FloatImage, y: FloatImage, rng: np.random.Generator) -> FloatImage:
    image = np.ones_like(x)
    for _ in range(int(rng.integers(60, 120))):
        cx, cy = rng.random(2)
        radius = float(rng.uniform(0.006, 0.02))
        dx = np.abs(x - cx)
        dy = np.abs(y - cy)
        distance = np.hypot(np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy))  # wrap around: tileable
        image[distance < radius] = float(rng.uniform(0.0, 0.6))
    return image


def _weave(x: FloatImage, y: FloatImage, rng: np.random.Generator) -> FloatImage:
    cells = int(rng.choice([4, 6, 8]))
    threads = int(rng.integers(3, 6))
    cell = (np.floor(x * cells) + np.floor(y * cells)) % 2
    across = 0.5 + 0.5 * np.cos(2 * math.pi * threads * cells * y)
    down = 0.5 + 0.5 * np.cos(2 * math.pi * threads * cells * x)
    return np.where(cell == 0, across, down)
