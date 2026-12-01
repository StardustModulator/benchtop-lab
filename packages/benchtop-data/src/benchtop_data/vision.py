# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-frame measurements of camera images, the input of the vision checks (D13–D15).

Videos are far too large to keep in memory, so the doctor decodes each episode's frames once and keeps only a
handful of numbers per frame (`CameraTrack`): brightness, clipped pixels, sharpness, how much changed since
the previous frame, and the exposure change since the previous frame; plus a small *background plate* (the
per-pixel median of a few evenly spaced frames, in which a moving arm mostly disappears) for D13.

Every measurement is taken on the frame's luma (Rec. 601) reduced by block averaging to at most
`ANALYSIS_WIDTH` pixels wide, so thresholds do not depend on the camera's resolution. Pure NumPy.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "ANALYSIS_WIDTH",
    "CHANGE_LEVELS",
    "CameraTrack",
    "analysis_luma",
    "measure_frames",
    "sharpness",
]

type FloatArray = npt.NDArray[np.float64]
type Float32Array = npt.NDArray[np.float32]
type UInt8Array = npt.NDArray[np.uint8]

ANALYSIS_WIDTH: Final = 320
"""Frames wider than this are reduced (by an integer block average) to at most this width before measuring."""

CHANGE_LEVELS: Final = 12.0
"""A pixel *changed* since the previous frame when its luma moved by more than this (of 255): well above the
sensor and compression noise of a still scene, well below the contrast of a moving arm's edge."""

DARK_LEVEL: Final = 10.0
"""Pixels at or below this luma are crushed to black."""

BRIGHT_LEVEL: Final = 245.0
"""Pixels at or above this luma are clipped to white."""

_GAIN_LOW: Final = 20.0
_GAIN_HIGH: Final = 235.0
_MIN_GAIN_PIXELS: Final = 0.05
_PLATE_FRAMES: Final = 9
_LUMA: Final = np.array([0.299, 0.587, 0.114], np.float32)
_COLOUR: Final = 3  # HWC dimensions
_GRAY: Final = 2  # HW dimensions
_LAPLACIAN: Final = 3  # smallest side the Laplacian needs


@dataclass(frozen=True, slots=True)
class CameraTrack:
    """What the doctor measured on one camera's frames in one episode, one value per frame.

    Attributes:
        height: Height of the original frames, in pixels.
        width: Width of the original frames, in pixels.
        brightness: Mean luma (0 to 255).
        dark: Fraction of pixels crushed to black (luma ≤ `DARK_LEVEL`).
        bright: Fraction of pixels clipped to white (luma ≥ `BRIGHT_LEVEL`).
        sharpness: Mean squared Laplacian of the luma (higher is sharper; blur lowers it).
        change: Fraction of pixels whose luma moved by more than `CHANGE_LEVELS` since the previous frame
            (`nan` for the first frame). 0 means the frame is a copy of the previous one, or nothing moved.
        gain: Natural log of the brightness ratio to the previous frame, as the median over pixels exposed
            well in both (0 for the first frame; `nan` when too few pixels are usable). A moving object
            barely changes it; an exposure or lighting change shifts every pixel and so shifts the median.
        plate: Background plate at analysis size: the per-pixel median luma of up to nine evenly spaced
            frames, `uint8`.
    """

    height: int
    width: int
    brightness: FloatArray
    dark: FloatArray
    bright: FloatArray
    sharpness: FloatArray
    change: FloatArray
    gain: FloatArray
    plate: UInt8Array

    def __post_init__(self) -> None:
        lengths = {
            len(self.brightness),
            len(self.dark),
            len(self.bright),
            len(self.sharpness),
            len(self.change),
            len(self.gain),
        }
        if len(lengths) != 1:
            msg = f"every per-frame series of a CameraTrack needs the same length, got {sorted(lengths)}"
            raise ValueError(msg)

    @property
    def n_frames(self) -> int:
        """Number of frames measured."""
        return len(self.brightness)

    @property
    def exposure(self) -> FloatArray:
        """Log exposure relative to the first frame: the running sum of `gain` (unknown steps count as 0)."""
        return np.cumsum(np.nan_to_num(self.gain, nan=0.0))


def analysis_luma(frame: npt.NDArray[np.generic]) -> Float32Array:
    """Convert a frame to luma and reduce it to at most `ANALYSIS_WIDTH` pixels wide.

    Args:
        frame: `uint8` image, HWC with 3 (RGB) or 4 (RGBA) channels, or HW grayscale.

    Returns:
        Luma, `float32` in 0 to 255.

    Raises:
        ValueError: If the frame is not an 8-bit image of one of those shapes.
    """
    image = np.asarray(frame)
    if image.dtype != np.uint8:
        raise ValueError(f"camera frames must be uint8 images, got {image.dtype}")
    if image.ndim == _COLOUR and image.shape[2] in {3, 4}:
        luma = image[:, :, :3].astype(np.float32) @ _LUMA
    elif image.ndim == _GRAY:
        luma = image.astype(np.float32)
    else:
        raise ValueError(f"camera frames must be HxW or HxWx3 images, got shape {image.shape}")
    if min(luma.shape) < 1:
        raise ValueError(f"camera frames must not be empty, got shape {image.shape}")
    factor = max(1, math.ceil(luma.shape[1] / ANALYSIS_WIDTH))
    if factor > 1:
        height, width = (luma.shape[0] // factor) * factor, (luma.shape[1] // factor) * factor
        if height == 0:
            factor = 1
        else:
            blocks = luma[:height, :width].reshape(height // factor, factor, width // factor, factor)
            luma = blocks.mean(axis=(1, 3), dtype=np.float32)
    return np.ascontiguousarray(luma, np.float32)


def sharpness(luma: Float32Array) -> float:
    """Mean squared 4-neighbour Laplacian of a luma image; 0 for images smaller than 3×3."""
    if luma.shape[0] < _LAPLACIAN or luma.shape[1] < _LAPLACIAN:
        return 0.0
    centre = luma[1:-1, 1:-1]
    laplacian = 4.0 * centre - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:]
    return float(np.mean(np.square(laplacian, dtype=np.float64)))


def _gain(previous: Float32Array, current: Float32Array) -> float:
    usable = (
        (previous >= _GAIN_LOW) & (previous <= _GAIN_HIGH) & (current >= _GAIN_LOW) & (current <= _GAIN_HIGH)
    )
    if usable.mean() < _MIN_GAIN_PIXELS:
        return math.nan
    ratio = np.log(current[usable]) - np.log(previous[usable])  # both >= _GAIN_LOW > 0
    return float(np.median(ratio))


def measure_frames(frames: Iterable[npt.NDArray[np.generic]]) -> CameraTrack:
    """Measure one camera's frames of one episode, in order, keeping only a few numbers per frame.

    The frames are consumed one at a time, so a whole episode never has to be in memory.

    Args:
        frames: The frames, `uint8` HWC RGB (or HW grayscale), all the same size.

    Returns:
        The measurements.

    Raises:
        ValueError: If there are no frames, a frame is not an 8-bit image, or the frames change size.
    """
    series: dict[str, list[float]] = {key: [] for key in ("brightness", "dark", "bright", "sharp", "change")}
    gains: list[float] = []
    kept: list[Float32Array] = []
    stride = 1
    previous: Float32Array | None = None
    size: tuple[int, int] | None = None
    for index, frame in enumerate(frames):
        shape = np.shape(frame)
        if size is None:
            size = (int(shape[0]), int(shape[1])) if len(shape) >= _GRAY else (0, 0)
        elif tuple(shape[:2]) != size:
            raise ValueError(f"frame {index} is {shape[:2]}, but the first frame was {size}")
        luma = analysis_luma(frame)
        series["brightness"].append(float(luma.mean()))
        series["dark"].append(float(np.mean(luma <= DARK_LEVEL)))
        series["bright"].append(float(np.mean(luma >= BRIGHT_LEVEL)))
        series["sharp"].append(sharpness(luma))
        if previous is None:
            series["change"].append(math.nan)
            gains.append(0.0)
        else:
            series["change"].append(float(np.mean(np.abs(luma - previous) > CHANGE_LEVELS)))
            gains.append(_gain(previous, luma))
        if index % stride == 0:
            kept.append(luma)
            if len(kept) == 2 * _PLATE_FRAMES:  # keep the plate frames evenly spaced: halve, double stride
                kept = kept[::2]
                stride *= 2
        previous = luma
    if size is None or previous is None:
        raise ValueError("a camera track needs at least one frame")
    if len(kept) > _PLATE_FRAMES:
        kept = [kept[round(i)] for i in np.linspace(0, len(kept) - 1, _PLATE_FRAMES)]
    plate = np.clip(np.rint(np.median(np.stack(kept), axis=0)), 0, 255).astype(np.uint8)
    return CameraTrack(
        height=size[0],
        width=size[1],
        brightness=np.asarray(series["brightness"]),
        dark=np.asarray(series["dark"]),
        bright=np.asarray(series["bright"]),
        sharpness=np.asarray(series["sharp"]),
        change=np.asarray(series["change"]),
        gain=np.asarray(gains),
        plate=plate,
    )
