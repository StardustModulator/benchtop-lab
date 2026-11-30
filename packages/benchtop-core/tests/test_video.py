# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `benchtop_core.video`: MP4 writing and reading with PyAV."""

from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_core.video import CODECS, read_mp4, write_mp4


def gradient(height: int, width: int, shade: int) -> npt.NDArray[np.uint8]:
    """A frame with structure (a horizontal ramp) so lossy coding is measurable, offset by `shade`."""
    ramp = np.linspace(0, 200, width, dtype=np.float64)[None, :, None]
    return np.clip(np.broadcast_to(ramp + shade, (height, width, 3)), 0, 255).astype(np.uint8)


def part_files(folder: Path) -> list[Path]:
    return sorted(folder.glob(".*.part.mp4"))


def test_round_trip_keeps_frames_size_and_content(tmp_path: Path) -> None:
    frames = [gradient(48, 64, shade) for shade in range(0, 50, 5)]
    info = write_mp4(iter(frames), tmp_path / "ramp.mp4", fps=30)
    assert (info.frames, info.height, info.width, info.fps) == (10, 48, 64, 30)
    assert info.codec in CODECS
    assert info.size_bytes == (tmp_path / "ramp.mp4").stat().st_size > 0
    assert info.seconds == pytest.approx(10 / 30)
    decoded = read_mp4(info.path)
    assert decoded.shape == (10, 48, 64, 3)
    assert decoded.dtype == np.uint8
    error = np.abs(decoded.astype(np.int16) - np.stack(frames).astype(np.int16))
    assert float(error.mean()) < 6.0  # lossy, but close
    assert part_files(tmp_path) == []


def test_odd_sizes_are_padded_to_even(tmp_path: Path) -> None:
    info = write_mp4([gradient(33, 45, 0)] * 3, tmp_path / "odd.mp4", fps=10)
    assert (info.height, info.width) == (34, 46)
    assert read_mp4(info.path).shape == (3, 34, 46, 3)


def test_existing_file_is_replaced(tmp_path: Path) -> None:
    target = tmp_path / "v.mp4"
    target.write_bytes(b"old")
    write_mp4([gradient(16, 16, 0)] * 2, target, fps=5)
    assert target.read_bytes() != b"old"
    assert read_mp4(target).shape[0] == 2


@pytest.mark.parametrize(
    ("frames", "match"),
    [
        ([], "no frames"),
        ([np.zeros((16, 16, 3), np.float32)], "uint8 RGB"),
        ([np.zeros((16, 16), np.uint8)], "uint8 RGB"),
        ([np.zeros((16, 16, 3), np.uint8), np.zeros((16, 18, 3), np.uint8)], "same size"),
    ],
)
def test_bad_frames_raise_and_leave_no_files(
    tmp_path: Path, frames: list[npt.NDArray[np.generic]], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        write_mp4(frames, tmp_path / "bad.mp4", fps=30)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_interrupted_writer_removes_its_temporary_file(tmp_path: Path) -> None:
    def frames() -> Iterator[npt.NDArray[np.uint8]]:
        yield gradient(16, 16, 0)
        raise KeyboardInterrupt

    target = tmp_path / "cut.mp4"
    target.write_bytes(b"keep me")
    with pytest.raises(KeyboardInterrupt):
        write_mp4(frames(), target, fps=30)
    assert target.read_bytes() == b"keep me"  # the old file is untouched until a video is complete
    assert part_files(tmp_path) == []


def test_bad_fps_and_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fps"):
        write_mp4([gradient(16, 16, 0)], tmp_path / "v.mp4", fps=0)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        write_mp4([gradient(16, 16, 0)], tmp_path / "missing" / "v.mp4", fps=30)


def test_falls_back_to_mpeg4_without_openh264(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(av, "codecs_available", {"mpeg4"})
    info = write_mp4([gradient(32, 32, s) for s in (0, 20, 40)], tmp_path / "m4.mp4", fps=30)
    assert info.codec == "mpeg4"
    assert read_mp4(info.path).shape == (3, 32, 32, 3)
