# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Episode videos for the failure gallery: an MP4, a GIF thumbnail and a poster frame (PLAN §7.3).

Every episode of a suite run with a [VideoPlan][benchtop_grade.video.VideoPlan] is filmed, because whether
it fails is only known at the end. Frames are rendered from one camera with a renderer of the video's own
size (the policy's observation images are not touched) and encoded while the episode runs, so memory stays
flat. When the episode ends the video is kept if it failed, or if it is one of the sampled successes, and
dropped otherwise. A kept episode gets three files under `<run_dir>/<folder>/<suite_id>/`:

- `seed-<seed>.mp4`: the whole episode at the control rate (H.264, `benchtop_core.video`).
- `seed-<seed>.gif`: a thumbnail of evenly spaced frames that plays **once** in at most 4.8 seconds
  and stops on the last frame, the outcome (WCAG 2.2.2: no motion longer than 5 s without a pause control).
- `seed-<seed>.png`: the first frame, a still poster for reduced-motion readers and the gallery grid.

Which successes are sampled depends only on the suite id and the seed (a SHA-256 draw), so 1 and N workers
keep the same videos. The episode record stores the MP4's path relative to the run folder;
[thumbnail_path][benchtop_grade.video.thumbnail_path] and [poster_path][benchtop_grade.video.poster_path]
derive the others.
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np
from PIL import Image

from benchtop_core.video import Mp4Writer
from benchtop_grade.errors import SuiteRunnerError
from benchtop_sim.render import CameraRenderer, RenderingUnavailableError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv

__all__ = [
    "EpisodeCapture",
    "VideoOptions",
    "VideoPlan",
    "gif_durations",
    "keep_video",
    "poster_path",
    "thumbnail_path",
    "write_gif",
    "write_poster",
]

GIF_PLAY_MS: Final[int] = 3600
"""How long the thumbnail takes to play, before it rests on the last frame."""

GIF_FINAL_HOLD_MS: Final[int] = 1200
"""How long the last frame (the outcome) is shown; play plus hold stays under five seconds."""

_SUITE_ID: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
"""Suite ids as the rubric allows them (`Identifier`), so a suite id is always a safe folder name."""

_GIF_FRAME_MS: Final[tuple[int, int]] = (40, 200)
"""Shortest and longest time a thumbnail frame is shown, in milliseconds."""


@dataclass(frozen=True, slots=True)
class VideoOptions:
    """What to film and which videos to keep.

    Attributes:
        camera: Scene camera to film, e.g. `front` or `wrist`.
        height: Video height in pixels.
        width: Video width in pixels.
        failures: Keep the video of every failed episode.
        success_fraction: Fraction of successes to keep, drawn per seed (0 keeps none, 1 keeps all).
        thumbnail_width: Width of the GIF thumbnail and poster in pixels (the height keeps the aspect).
        thumbnail_frames: Fewest frames in a thumbnail; a long episode gets up to twice this many.

    Raises:
        ValueError: If a size or the fraction is out of range.
    """

    camera: str = "front"
    height: int = 240
    width: int = 320
    failures: bool = True
    success_fraction: float = 0.1
    thumbnail_width: int = 240
    thumbnail_frames: int = 24

    def __post_init__(self) -> None:
        problems = []
        if not self.camera:
            problems.append("camera must name a scene camera, e.g. 'front'")
        for name in ("height", "width", "thumbnail_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 16 <= value <= 1920:  # noqa: PLR2004
                problems.append(f"{name} must be an integer from 16 to 1920 pixels, got {value!r}")
        fraction: object = self.success_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0.0 <= fraction <= 1.0:
            problems.append(f"success_fraction must be between 0 and 1, got {self.success_fraction!r}")
        frames: object = self.thumbnail_frames
        if isinstance(frames, bool) or not isinstance(frames, int) or not 2 <= frames <= 120:  # noqa: PLR2004
            problems.append(f"thumbnail_frames must be an integer from 2 to 120, got {frames!r}")
        if problems:
            raise ValueError("VideoOptions: " + "; ".join(problems) + ".")


@dataclass(frozen=True, slots=True)
class VideoPlan:
    """Where a suite run puts its videos, and which ones it keeps.

    Attributes:
        run_dir: The run folder; `results.json` stores video paths relative to it.
        folder: Folder of the videos inside the run folder, `/`-separated. A comparison of several
            policies gives each its own, e.g. `artifacts/videos/act`.
        options: What to film and keep.

    Raises:
        ValueError: If `folder` is absolute or leaves the run folder.
    """

    run_dir: Path
    folder: str = "artifacts/videos"
    options: VideoOptions = field(default_factory=VideoOptions)

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_dir", Path(self.run_dir))
        parts = PurePosixPath(self.folder).parts
        bad = not parts or self.folder.startswith(("/", "\\")) or ".." in parts or "\\" in self.folder
        if bad or ":" in self.folder:
            raise ValueError(
                f"VideoPlan: folder {self.folder!r} must be a relative '/'-separated path inside the run "
                "folder, e.g. 'artifacts/videos'."
            )

    def relative_path(self, suite_id: str, seed: int) -> str:
        """Path of an episode's MP4 relative to the run folder, as the episode record stores it."""
        return f"{PurePosixPath(self.folder) / suite_id / f'seed-{seed}.mp4'}"

    def path(self, suite_id: str, seed: int) -> Path:
        """Absolute path of an episode's MP4."""
        return self.run_dir / self.relative_path(suite_id, seed)


def keep_video(*, success: bool, seed: int, suite_id: str, options: VideoOptions) -> bool:
    """Whether an episode's video is kept.

    Failures are kept when `options.failures` is set. A success is kept when a SHA-256 draw from the suite
    id and the seed falls below `options.success_fraction`, so the choice does not depend on the order or
    the process the episode ran in.

    Examples:
        >>> keep_video(success=False, seed=3, suite_id="exam", options=VideoOptions())
        True
        >>> keep_video(success=True, seed=3, suite_id="exam", options=VideoOptions(success_fraction=0.0))
        False
    """
    if not success:
        return options.failures
    digest = hashlib.sha256(f"benchtop-video:{suite_id}:{seed}".encode()).digest()
    draw = int.from_bytes(digest[:8], "big") / 2**64
    return draw < options.success_fraction


def thumbnail_path(video: str | Path) -> str | Path:
    """The GIF thumbnail beside a video (`seed-3.mp4` → `seed-3.gif`), as a `str` or `Path` like `video`."""
    return _sibling(video, ".gif")


def poster_path(video: str | Path) -> str | Path:
    """The PNG poster beside a video (`seed-3.mp4` → `seed-3.png`), as a `str` or `Path` like `video`."""
    return _sibling(video, ".png")


def _sibling(video: str | Path, suffix: str) -> str | Path:
    if isinstance(video, Path):
        return video.with_suffix(suffix)
    return str(PurePosixPath(video).with_suffix(suffix))


class _Reservoir:
    """Keep between `size` and `2 * size - 1` evenly spaced frames of a stream of unknown length.

    Every `stride`-th frame is kept; when the buffer fills, every other frame is dropped and the stride
    doubles. The first frame is always kept and the last one is added by `frames()`.
    """

    def __init__(self, size: int) -> None:
        self._size = size
        self._stride = 1
        self._seen = 0
        self._kept: list[npt.NDArray[np.uint8]] = []
        self._last: npt.NDArray[np.uint8] | None = None

    def add(self, frame: npt.NDArray[np.uint8]) -> None:
        if self._seen % self._stride == 0:
            self._kept.append(frame)
            if len(self._kept) >= 2 * self._size:
                self._kept = self._kept[::2]
                self._stride *= 2
        self._last = frame
        self._seen += 1

    def frames(self) -> list[npt.NDArray[np.uint8]]:
        if self._last is not None and (not self._kept or self._kept[-1] is not self._last):
            return [*self._kept, self._last]
        return list(self._kept)


class EpisodeCapture:
    """Film the episodes one worker runs.

    Call `start(env, seed)` after `env.reset`, `frame(env)` after every `env.step`, and `finish(success)`
    (or `abort()`) at the end. `close()` releases the renderer.

    Args:
        plan: Where videos go and which are kept.
        suite_id: The suite, used in paths and in the success sampling.
    """

    def __init__(self, plan: VideoPlan, suite_id: str) -> None:
        if not _SUITE_ID.fullmatch(suite_id):
            raise SuiteRunnerError(
                f"Suite id {suite_id!r} cannot name a video folder.",
                cause="Video paths are <folder>/<suite_id>/seed-<seed>.mp4 inside the run folder.",
                fix="Use a suite id like 'exam_nominal': a lower-case letter, then letters, digits or '_'.",
            )
        self.plan = plan
        self.suite_id = suite_id
        self._renderer: CameraRenderer | None = None
        self._model: mujoco.MjModel | None = None
        self._writer: Mp4Writer | None = None
        self._reservoir = _Reservoir(plan.options.thumbnail_frames)
        self._seed: int | None = None

    def start(self, env: BenchtopEnv, seed: int) -> None:
        """Begin filming an episode that `env` was just reset for. A video still open is dropped.

        Raises:
            SuiteRunnerError: If the camera does not exist, the size does not fit, or rendering fails.
        """
        self.abort()
        options = self.plan.options
        if not options.failures and not keep_video(
            success=True, seed=seed, suite_id=self.suite_id, options=options
        ):
            self._seed = None  # this video could never be kept: skip rendering it
            return
        target = self.plan.path(self.suite_id, seed)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            self._writer = Mp4Writer(target, fps=max(1, round(env.fps)))
        except OSError as exc:
            raise SuiteRunnerError(
                f"Could not start the video of seed {seed} in {target.parent}: {exc}.",
                cause="The run folder is not writable, or the disk is full.",
                fix="Choose another run folder for VideoPlan(run_dir=...), or pass videos=None.",
            ) from exc
        self._reservoir = _Reservoir(options.thumbnail_frames)
        self._seed = seed
        self.frame(env)

    def frame(self, env: BenchtopEnv) -> None:
        """Film the current state of `env`. Does nothing when no episode is being filmed."""
        if self._writer is None:
            return
        image = self._render(env)
        self._writer.add(image)
        self._reservoir.add(image)

    def finish(self, *, success: bool) -> str | None:
        """End the episode: keep its video, thumbnail and poster, or drop them.

        Returns:
            The MP4's path relative to the run folder when the video is kept, else `None`. A video an
            earlier run left for the same seed is deleted when this one is not kept.
        """
        writer, seed = self._writer, self._seed
        self._writer = None
        if writer is None or seed is None:
            return None
        options = self.plan.options
        if not keep_video(success=success, seed=seed, suite_id=self.suite_id, options=options):
            writer.abort()
            for stale in (writer.path, thumbnail_path(writer.path), poster_path(writer.path)):
                Path(stale).unlink(missing_ok=True)
            return None
        try:
            writer.close()
            frames = self._reservoir.frames()
            write_gif(frames, Path(thumbnail_path(writer.path)), width=options.thumbnail_width)
            write_poster(frames[0], Path(poster_path(writer.path)), width=options.thumbnail_width)
        except OSError as exc:
            raise SuiteRunnerError(
                f"Could not save the video of seed {seed}: {exc}.",
                cause="The disk is full or the run folder is not writable.",
                fix=f"Free space or choose another run folder than {self.plan.run_dir}.",
            ) from exc
        except ValueError as exc:
            raise SuiteRunnerError(
                f"Could not save the video of seed {seed}: {exc}.",
                cause="The rendered frames were not usable RGB images.",
                fix="This is a bug in the video capture; report it with the seed.",
            ) from exc
        return self.plan.relative_path(self.suite_id, seed)

    def abort(self) -> None:
        """Drop the episode being filmed, if any."""
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.abort()

    def close(self) -> None:
        """Drop any open video and release the renderer. Safe to call more than once."""
        self.abort()
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.close()

    def _render(self, env: BenchtopEnv) -> npt.NDArray[np.uint8]:
        options = self.plan.options
        if self._renderer is None or self._model is not env.model:
            if self._renderer is not None:
                self._renderer.close()
            if mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, options.camera) < 0:
                raise SuiteRunnerError(
                    f"The {env.task!r} scene has no camera {options.camera!r} to film.",
                    cause="VideoOptions.camera names a camera of the scene.",
                    fix="Use VideoOptions(camera='front') or 'wrist'.",
                )
            try:
                self._renderer = CameraRenderer(env.model, height=options.height, width=options.width)
            except ValueError as exc:
                raise SuiteRunnerError(
                    str(exc),
                    cause="The video size is larger than the scene's offscreen buffer.",
                    fix=str(exc),
                ) from exc
            self._model = env.model
        try:
            return self._renderer.render(env.data, options.camera)
        except RenderingUnavailableError as exc:
            raise SuiteRunnerError(
                "Could not render the episode video.",
                cause=str(exc),
                fix="Set MUJOCO_GL=egl (or osmesa), or run the suite without videos.",
            ) from exc


def write_gif(
    frames: Sequence[npt.NDArray[np.uint8]],
    path: Path,
    *,
    width: int = 240,
    play_ms: int = GIF_PLAY_MS,
    hold_ms: int = GIF_FINAL_HOLD_MS,
) -> Path:
    """Write frames as a GIF that plays once and rests on its last frame.

    The frames share one 255-colour palette built from all of them, so colours do not flicker between frames.
    The file is written beside `path` and renamed into place.

    Args:
        frames: `(height, width, 3)` `uint8` RGB images, all the same size, at least one.
        path: Where to write; its folder must exist.
        width: Output width in pixels; the height keeps the aspect ratio. Frames are never enlarged.
        play_ms: Time to play every frame but the last, in milliseconds (each frame 40–200 ms).
        hold_ms: Time the last frame is shown before the animation stops.

    Returns:
        `path`.

    Raises:
        ValueError: If there are no frames or a frame is not an RGB `uint8` image of the first one's size.
    """
    images = _fit(_thumbnails(frames, width), play_ms)
    durations = gif_durations(len(images), play_ms=play_ms, hold_ms=hold_ms)
    palette = _palette(images)
    quantized = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.part")
    try:
        # No `loop` key: the GIF has no NETSCAPE loop block, so browsers play it once and stop.
        quantized[0].save(
            temporary,
            format="GIF",
            save_all=True,
            append_images=quantized[1:],
            duration=durations,
            disposal=1,
            optimize=False,
        )
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def gif_durations(count: int, *, play_ms: int = GIF_PLAY_MS, hold_ms: int = GIF_FINAL_HOLD_MS) -> list[int]:
    """Frame times of a thumbnail: equal steps (40–200 ms, whole 10 ms) that fit in `play_ms`, then the hold.

    The total is at most `play_ms + hold_ms` whenever `count - 1 <= play_ms // 40` (`write_gif` drops frames
    evenly until that holds).

    Examples:
        >>> gif_durations(4)
        [200, 200, 200, 1200]
        >>> sum(gif_durations(91)) <= GIF_PLAY_MS + GIF_FINAL_HOLD_MS
        True
    """
    if count < 1:
        raise ValueError(f"gif_durations: a GIF needs at least one frame, got {count}.")
    low, high = _GIF_FRAME_MS
    each = min(high, max(low, (play_ms // max(1, count - 1)) // 10 * 10))
    return [each] * (count - 1) + [hold_ms]


def _fit(images: list[Image.Image], play_ms: int) -> list[Image.Image]:
    """Drop frames evenly (keeping the first and the last) until every frame but the last gets >= 40 ms."""
    room = max(1, play_ms // _GIF_FRAME_MS[0])  # frames that can play before the last one
    if len(images) - 1 <= room:
        return images
    picks = np.unique(np.round(np.linspace(0, len(images) - 2, room)).astype(int))
    return [images[int(i)] for i in picks] + [images[-1]]


def write_poster(frame: npt.NDArray[np.uint8], path: Path, *, width: int = 240) -> Path:
    """Write one frame as a PNG at the thumbnail size (written beside `path`, then renamed into place).

    Raises:
        ValueError: If `frame` is not a `(height, width, 3)` `uint8` image.
    """
    (image,) = _thumbnails([frame], width)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.part")
    try:
        image.save(temporary, format="PNG", optimize=True)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def _thumbnails(frames: Sequence[npt.NDArray[np.uint8]], width: int) -> list[Image.Image]:
    if not frames:
        raise ValueError("write_gif: no frames to write.")
    shape = np.asarray(frames[0]).shape
    images = []
    for index, frame in enumerate(frames):
        array = np.asarray(frame)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3 or array.shape != shape:  # noqa: PLR2004
            raise ValueError(
                f"write_gif: frame {index} must be a {shape} uint8 RGB image like the first, "
                f"got shape {array.shape} and dtype {array.dtype}."
            )
        images.append(Image.fromarray(array))
    source_height, source_width = shape[:2]
    target_width = min(width, source_width)
    if target_width == source_width:
        return images
    target_height = max(1, math.floor(source_height * target_width / source_width + 0.5))
    return [image.resize((target_width, target_height), Image.Resampling.LANCZOS) for image in images]


def _palette(images: Sequence[Image.Image]) -> Image.Image:
    """One adaptive palette for every frame: quantize a strip of (up to 16) evenly chosen frames."""
    step = max(1, len(images) // 16)
    chosen = list(images[::step])
    width, height = chosen[0].size
    strip = Image.new("RGB", (width, height * len(chosen)))
    for row, image in enumerate(chosen):
        strip.paste(image, (0, row * height))
    return strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
