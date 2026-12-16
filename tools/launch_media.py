# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The pure parts of the launch assets (S69): frame sampling, composing and GIF encoding, the size budgets and
the manifest check. `tools/launch_assets.py` renders and screenshots; this module never touches the simulator,
the grader or a browser, so `check` and its tests run anywhere.
"""

from __future__ import annotations

import hashlib
import io
import json
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy.typing as npt

    Frame = npt.NDArray[np.uint8]

__all__ = [
    "GIF_BUDGET",
    "GUTTER",
    "GUTTER_RGB",
    "MANIFEST",
    "PNG_BUDGET",
    "TOTAL_BUDGET",
    "budget_problems",
    "compose",
    "encode_gif",
    "frame_ms",
    "manifest_problems",
    "sample",
    "sha256",
]

MANIFEST: Final = "manifest.json"

GIF_BUDGET: Final = 1_000_000
"""Bytes per GIF: under the pre-commit large-file limit (1,024 KB); ADR-074 lifts the 300 KB rule."""
PNG_BUDGET: Final = 300_000
"""Bytes per screenshot: the ui-excellence skill keeps committed images under 300 KB."""
TOTAL_BUDGET: Final = 3_000_000
"""Bytes for the whole folder (ADR-074)."""

GUTTER: Final = 4
GUTTER_RGB: Final = (0xF2, 0xF1, 0xEC)
"""`--color-bg` (paper-50) between the two camera views."""
MIN_COLORS: Final = 2
MAX_COLORS: Final = 256
GIF_TICK_MS: Final = 10
"""GIF frame delays are stored in hundredths of a second."""
SWATCH_EVERY: Final = 8
"""The shared palette is fitted to every this-many-th frame (and the last)."""


def sample(frames: Sequence[Frame], stride: int) -> list[Frame]:
    """Every `stride`-th frame from the first, always ending on the last one."""
    if stride < 1:
        raise ValueError(f"stride must be at least 1, got {stride}")
    if not frames:
        return []
    picked = list(frames[::stride])
    if (len(frames) - 1) % stride:
        picked.append(frames[-1])
    return picked


def frame_ms(stride: int, fps: int) -> int:
    """The delay a GIF can store for every `stride`-th frame of a `fps` clip (a multiple of 10 ms)."""
    if stride < 1 or fps < 1:
        raise ValueError(f"stride and fps must be at least 1, got {stride} and {fps}")
    return max(GIF_TICK_MS, round(1000 * stride / fps / GIF_TICK_MS) * GIF_TICK_MS)


def compose(views: Sequence[Frame]) -> Frame:
    """Camera views of one moment side by side, separated by a `GUTTER`-px paper-coloured rule."""
    if not views:
        raise ValueError("compose needs at least one view")
    height = views[0].shape[0]
    if any(view.shape[0] != height for view in views):
        raise ValueError("all views must have the same height")
    gutter = np.empty((height, GUTTER, 3), dtype=np.uint8)
    gutter[:] = GUTTER_RGB
    parts: list[Frame] = []
    for index, view in enumerate(views):
        if index:
            parts.append(gutter)
        parts.append(view)
    composed: Frame = np.concatenate(parts, axis=1)
    return composed


def encode_gif(frames: Sequence[Frame], *, delay_ms: int, colors: int, hold_frames: int = 0) -> bytes:
    """A looping GIF of `frames` with one shared palette (no flicker) and no dithering (small files).

    The palette is fitted to every `SWATCH_EVERY`-th frame at once, so colours that appear only late in the
    clip (a cube in the box) still get entries. `hold_frames` repeats the last frame at the end.
    """
    if not frames:
        raise ValueError("encode_gif needs at least one frame")
    if not MIN_COLORS <= colors <= MAX_COLORS:
        raise ValueError(f"colors must be in [{MIN_COLORS}, {MAX_COLORS}], got {colors}")
    swatch = Image.fromarray(np.concatenate([*frames[::SWATCH_EVERY], frames[-1]], axis=0))
    palette = swatch.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    images = [Image.fromarray(frame).quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    images += [images[-1]] * hold_frames
    buffer = io.BytesIO()
    images[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=delay_ms,
        loop=0,
        optimize=True,
    )
    return buffer.getvalue()


def budget_problems(sizes: dict[str, int]) -> list[str]:
    """What breaks the size budgets, one sentence each (empty when everything fits)."""
    problems = []
    for name, size in sorted(sizes.items()):
        limit = GIF_BUDGET if name.endswith(".gif") else PNG_BUDGET if name.endswith(".png") else None
        if limit is not None and size > limit:
            problems.append(f"{name} is {size:,} bytes, over its budget of {limit:,}")
    total = sum(sizes.values())
    if total > TOTAL_BUDGET:
        problems.append(f"the assets total {total:,} bytes, over the budget of {TOTAL_BUDGET:,}")
    return problems


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entries(path: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The manifest's assets, or why they cannot be read."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return {}, [f"{path} cannot be read ({error}); rerun tools/launch_assets.py gifs and cards"]
    assets = document.get("assets") if isinstance(document, dict) else None
    if not isinstance(assets, dict):
        return {}, [f"{path} has no `assets` object; rerun tools/launch_assets.py gifs and cards"]
    entries: dict[str, dict[str, Any]] = {}
    problems = []
    for name, entry in assets.items():
        bad = not isinstance(entry, dict)
        bad = bad or not isinstance(entry.get("bytes"), int) or not isinstance(entry.get("sha256"), str)
        if bad:
            problems.append(f"{name}'s manifest entry has no `bytes` and `sha256`; rerun the tool")
        else:
            entries[name] = entry
    return entries, problems


def _entry_problems(name: str, entry: dict[str, Any], folder: Path, root: Path) -> list[str]:
    file = folder / name
    if not file.is_file():
        return [f"{name} is in the manifest but not in {folder}"]
    problems = []
    if file.stat().st_size != entry["bytes"] or sha256(file) != entry["sha256"]:
        problems.append(f"{name} changed since the manifest was written; rerun the tool")
    if not entry.get("alt"):
        problems.append(f"{name} has no alt text")
    source = entry.get("source")
    if isinstance(source, dict) and "results" in source:
        results = root / str(source["results"])
        if not results.is_file() or sha256(results) != source.get("results_sha256"):
            problems.append(f"{name} shows an old {source['results']}; rerun tools/launch_assets.py cards")
    return problems


def manifest_problems(folder: Path, root: Path) -> list[str]:
    """What is wrong with `folder` against its manifest: unreadable, missing, changed, unlisted, stale, big.

    Args:
        folder: The assets folder with `manifest.json`.
        root: The repository root that report-card sources (`results.json` paths) are relative to.
    """
    path = folder / MANIFEST
    if not path.is_file():
        return [f"{path} is missing; run tools/launch_assets.py gifs and cards"]
    entries, problems = _entries(path)
    for name, entry in sorted(entries.items()):
        problems += _entry_problems(name, entry, folder, root)
    for file in sorted(folder.iterdir()):
        if file.suffix in {".gif", ".png"} and file.name not in entries:
            problems.append(f"{file.name} is not in the manifest")
    sizes = {file.name: file.stat().st_size for file in folder.iterdir() if file.suffix in {".gif", ".png"}}
    return problems + budget_problems(sizes)
