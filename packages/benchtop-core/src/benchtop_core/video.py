# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write and read MP4 videos of rendered frames with PyAV (PLAN §10: PyAV, BSD-3).

Videos are H.264 in `yuv420p`, which every browser and video player plays. The encoder is OpenH264
(BSD-2-Clause, shipped in PyAV's wheels); MPEG-4 Part 2 is the fallback when a PyAV build lacks it. A video is
written to a temporary file beside the target and renamed into place, so an interrupted run never leaves a
truncated file under the requested name.

Examples:
    >>> import numpy as np, tempfile, pathlib
    >>> frames = [np.full((64, 96, 3), shade, np.uint8) for shade in range(0, 250, 25)]
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     info = write_mp4(frames, pathlib.Path(folder) / "grey.mp4", fps=10)
    ...     (info.frames, info.width, info.height, read_mp4(info.path).shape)
    (10, 96, 64, (10, 64, 96, 3))
"""

from __future__ import annotations

import itertools
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import av
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

__all__ = ["CODECS", "VideoInfo", "read_mp4", "write_mp4"]

CODECS: Final[tuple[str, ...]] = ("libopenh264", "mpeg4")
"""Encoders in order of preference: the first one this PyAV build has is used."""

_BITS_PER_PIXEL: Final = 0.15  # per frame; ~1.4 Mbit/s for 640x480 at 30 fps, crisp for rendered scenes


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """What `write_mp4` wrote.

    Attributes:
        path: The video file.
        frames: Number of frames.
        width: Frame width in pixels (even; odd input sizes gain one edge pixel).
        height: Frame height in pixels (even).
        fps: Frames per second.
        codec: Encoder used, e.g. `"libopenh264"`.
        size_bytes: File size.
    """

    path: Path
    frames: int
    width: int
    height: int
    fps: int
    codec: str
    size_bytes: int

    @property
    def seconds(self) -> float:
        """Duration in seconds."""
        return self.frames / self.fps


def _codec() -> str:
    for name in CODECS:
        if name in av.codecs_available:
            return name
    raise RuntimeError(  # pragma: no cover - every PyAV wheel ships mpeg4
        f"PyAV has none of the video encoders {list(CODECS)}. Reinstall it: uv sync --reinstall-package av"
    )


def _even(frame: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Pad an odd height or width by repeating the last row or column (yuv420p needs even sizes)."""
    height, width = frame.shape[:2]
    if height % 2 == 0 and width % 2 == 0:
        return frame
    return np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")


def write_mp4(
    frames: Iterable[npt.NDArray[np.uint8]], path: str | os.PathLike[str], *, fps: int
) -> VideoInfo:
    """Encode RGB frames as an MP4 video.

    Args:
        frames: `(height, width, 3)` `uint8` RGB images, all the same size, at least one.
        path: Where to write the video; its folder must exist. An existing file is replaced.
        fps: Frames per second, positive.

    Returns:
        What was written.

    Raises:
        ValueError: If `fps` is not positive, there are no frames, or a frame has the wrong shape or dtype.
        FileNotFoundError: If the folder does not exist.
    """
    if fps <= 0:
        raise ValueError(f"write_mp4: `fps` must be positive, got {fps}.")
    target = Path(path)
    if not target.parent.is_dir():
        raise FileNotFoundError(f"write_mp4: the folder {target.parent} does not exist; create it first.")
    codec = _codec()
    # Created with `touch` rather than `mkstemp` so the video gets the permissions any new file would (umask).
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(6)}.part.mp4")
    temporary.touch(exist_ok=False)
    count = 0
    try:  # whatever fails (a bad frame, the renderer, Ctrl-C), the temporary file is removed
        iterator = iter(frames)
        first = next(iterator, None)
        if first is None:
            raise ValueError("write_mp4: no frames to write.")
        shape = _check_frame(first, 0, None).shape[:2]
        height, width = _even(np.asarray(first)).shape[:2]
        with av.open(os.fspath(temporary), mode="w", format="mp4") as container:
            stream = container.add_stream(codec, rate=fps)
            if not isinstance(stream, av.VideoStream):  # pragma: no cover - CODECS are video encoders
                raise TypeError(f"write_mp4: {codec} did not open a video stream.")
            stream.height, stream.width = height, width
            stream.pix_fmt = "yuv420p"
            stream.bit_rate = int(_BITS_PER_PIXEL * width * height * fps)
            for frame in itertools.chain((first,), iterator):
                image = _even(_check_frame(frame, count, (shape[0], shape[1])))
                container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
                count += 1
            container.mux(stream.encode(None))
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return VideoInfo(target, count, width, height, fps, codec, target.stat().st_size)


def _check_frame(frame: object, index: int, shape: tuple[int, int] | None) -> npt.NDArray[np.uint8]:
    image = np.asarray(frame)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:  # noqa: PLR2004
        raise ValueError(
            f"write_mp4: frame {index} must be a (height, width, 3) uint8 RGB image, "
            f"got shape {image.shape} and dtype {image.dtype}."
        )
    if shape is not None and (image.shape[0], image.shape[1]) != shape:
        raise ValueError(
            f"write_mp4: frame {index} is {image.shape[0]}x{image.shape[1]}, but the video is "
            f"{shape[0]}x{shape[1]}; every frame must have the same size."
        )
    return image


def read_mp4(path: str | os.PathLike[str]) -> npt.NDArray[np.uint8]:
    """Decode every frame of a video.

    Args:
        path: A video file.

    Returns:
        `(frames, height, width, 3)` `uint8` RGB.
    """
    with av.open(os.fspath(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    return np.stack(frames).astype(np.uint8, copy=False)
