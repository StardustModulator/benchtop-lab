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

import contextlib
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

import av
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

__all__ = ["CODECS", "Mp4Writer", "VideoInfo", "read_mp4", "write_mp4"]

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
    with Mp4Writer(path, fps=fps) as writer:
        for frame in frames:
            writer.add(frame)
        return writer.close()


class Mp4Writer:
    """Encode an MP4 one frame at a time, for videos recorded while something runs.

    Frames are encoded as they arrive, so a long episode never sits in memory. The video goes to a hidden
    temporary file beside `path`; `close()` renames it into place and `abort()` deletes it, so the requested
    name only ever holds a finished video. Used as a context manager, an exception aborts the video.

    Args:
        path: Where the finished video goes; its folder must exist. An existing file is replaced on `close()`.
        fps: Frames per second, positive.

    Raises:
        ValueError: If `fps` is not positive.
        FileNotFoundError: If the folder does not exist.

    Examples:
        >>> import numpy as np, tempfile, pathlib
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     with Mp4Writer(pathlib.Path(folder) / "clip.mp4", fps=10) as writer:
        ...         for shade in (0, 120, 240):
        ...             writer.add(np.full((32, 48, 3), shade, np.uint8))
        ...         info = writer.close()
        ...     (info.frames, info.width, info.height)
        (3, 48, 32)
    """

    def __init__(self, path: str | os.PathLike[str], *, fps: int) -> None:
        if fps <= 0:
            raise ValueError(f"write_mp4: `fps` must be positive, got {fps}.")
        self.path = Path(path)
        if not self.path.parent.is_dir():
            raise FileNotFoundError(
                f"write_mp4: the folder {self.path.parent} does not exist; create it first."
            )
        self.fps = fps
        self._codec = _codec()
        self._temporary: Path | None = None
        self._container: av.container.OutputContainer | None = None
        self._stream: av.VideoStream | None = None
        self._shape: tuple[int, int] | None = None
        self._count = 0
        self._finished = False

    @property
    def frames(self) -> int:
        """Frames added so far."""
        return self._count

    def add(self, frame: npt.NDArray[np.uint8]) -> None:
        """Encode one `(height, width, 3)` `uint8` RGB frame, the same size as the first one.

        Raises:
            ValueError: If the frame has the wrong shape, dtype or size. The video is aborted.
            RuntimeError: If the writer was already closed or aborted.
        """
        if self._finished:
            raise RuntimeError("write_mp4: this video was already closed or aborted; start a new one.")
        try:
            image = _check_frame(frame, self._count, self._shape)
            if self._stream is None or self._container is None:
                self._container, self._stream = self._open(image)
            video_frame = av.VideoFrame.from_ndarray(_even(image), format="rgb24")
            self._container.mux(self._stream.encode(video_frame))
            self._count += 1
        except BaseException:
            self.abort()
            raise

    def close(self) -> VideoInfo:
        """Finish the video and move it to `path`.

        Returns:
            What was written.

        Raises:
            ValueError: If no frame was added (nothing is written).
            RuntimeError: If the writer was already closed or aborted.
        """
        if self._finished:
            raise RuntimeError("write_mp4: this video was already closed or aborted; start a new one.")
        if self._stream is None or self._container is None or self._temporary is None:
            self.abort()
            raise ValueError("write_mp4: no frames to write.")
        try:
            self._container.mux(self._stream.encode(None))
            self._container.close()
            self._temporary.replace(self.path)
        except BaseException:
            self.abort()
            raise
        self._finished = True
        width, height = self._stream.width, self._stream.height
        size = self.path.stat().st_size
        return VideoInfo(self.path, self._count, width, height, self.fps, self._codec, size)

    def abort(self) -> None:
        """Drop the video: close the encoder and delete the temporary file. Safe to call more than once."""
        self._finished = True
        container, self._container = self._container, None
        if container is not None:
            # An encoder that cannot flush is being discarded anyway.
            with contextlib.suppress(Exception):
                container.close()
        if self._temporary is not None:
            self._temporary.unlink(missing_ok=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        if kind is not None or not self._finished:
            self.abort()

    def _open(self, first: npt.NDArray[np.uint8]) -> tuple[av.container.OutputContainer, av.VideoStream]:
        self._shape = (int(first.shape[0]), int(first.shape[1]))
        height, width = _even(first).shape[:2]
        # Created with `touch` rather than `mkstemp`, so the video gets the permissions any new file would.
        self._temporary = self.path.with_name(f".{self.path.name}.{secrets.token_hex(6)}.part.mp4")
        self._temporary.touch(exist_ok=False)
        container = av.open(os.fspath(self._temporary), mode="w", format="mp4")
        self._container = container  # set before anything can fail, so abort() closes it
        stream = container.add_stream(self._codec, rate=self.fps)
        if not isinstance(stream, av.VideoStream):  # pragma: no cover - CODECS are video encoders
            raise TypeError(f"write_mp4: {self._codec} did not open a video stream.")
        stream.height, stream.width = height, width
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = int(_BITS_PER_PIXEL * width * height * self.fps)
        return container, stream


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
