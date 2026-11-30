# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop envs view`: watch a task, in MuJoCo's interactive viewer or as an MP4 of a scripted sweep.

With a display, the task opens in `mujoco.viewer` and the arm plays the scripted joint sweep
(`benchtop_sim.sweep`) in real time, one seeded episode after another, until the window is closed. Without one
(a server, CI, `MUJOCO_GL=egl`), the same sweep is rendered offscreen from the task's cameras and written as
an MP4 video. Both modes drive the environment through `BenchtopEnv.step`, so what you watch is what a policy
gets.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from benchtop_core.video import VideoInfo
    from benchtop_sim import BenchtopEnv

__all__ = [
    "HEADLESS_GL",
    "DisplayCheck",
    "SweepEpisode",
    "ViewMode",
    "detect_display",
    "frames_of",
    "make_view_env",
    "play_in_viewer",
    "render_sweep_video",
    "resolve_mode",
    "sweep_episode",
    "tile",
]

ViewMode = Literal["auto", "window", "video"]
HEADLESS_GL: Final = frozenset({"egl", "osmesa"})
"""`MUJOCO_GL` values that ask for offscreen rendering: `envs view` then writes a video."""


@dataclass(frozen=True, slots=True)
class DisplayCheck:
    """Whether an interactive window can be opened, and why.

    Attributes:
        available: A display is there.
        reason: One phrase for the user, e.g. `"DISPLAY=:0"` or `"no DISPLAY or WAYLAND_DISPLAY is set"`.
    """

    available: bool
    reason: str


def detect_display(env: Mapping[str, str], platform: str) -> DisplayCheck:
    """Decide whether a window can be opened.

    Args:
        env: The environment variables.
        platform: `sys.platform`.

    Returns:
        Not available when `MUJOCO_GL` asks for offscreen rendering, or on Linux and other Unix systems
        without `DISPLAY` or `WAYLAND_DISPLAY`; available on macOS and Windows otherwise.
    """
    backend = env.get("MUJOCO_GL", "").strip().lower()
    if backend in HEADLESS_GL:
        return DisplayCheck(available=False, reason=f"MUJOCO_GL={backend} asks for offscreen rendering")
    if platform in {"darwin", "win32"}:
        return DisplayCheck(available=True, reason=f"desktop platform ({platform})")
    for name in ("WAYLAND_DISPLAY", "DISPLAY"):
        if env.get(name):
            return DisplayCheck(available=True, reason=f"{name}={env[name]}")
    return DisplayCheck(available=False, reason="no DISPLAY or WAYLAND_DISPLAY is set")


def resolve_mode(requested: ViewMode, display: DisplayCheck) -> Literal["window", "video"]:
    """Pick the mode: `auto` opens a window when there is a display and writes a video otherwise.

    Raises:
        ValueError: If a window is requested but there is no display.
    """
    if requested == "video" or (requested == "auto" and not display.available):
        return "video"
    if not display.available:
        raise ValueError(f"No window can be opened here: {display.reason}.")
    return "window"


def make_view_env(
    task: str,
    *,
    cameras: Sequence[str] = ("front", "wrist"),
    size: tuple[int, int] = (480, 640),
    region: str = "in_distribution",
    render: bool = True,
) -> BenchtopEnv:
    """The environment `envs view` drives: the task's defaults, larger images, and no early time limit.

    Args:
        task: A registered task name.
        cameras: Cameras to render (video mode); ignored when `render` is false.
        size: `(height, width)` of each camera image.
        region: Workspace region of the initial states.
        render: Whether frames are rendered (video) or only physics runs (the viewer draws its own).

    Raises:
        ValueError: If the task, a camera, the size or the region is unknown or invalid.
    """
    from benchtop_sim import BenchtopEnv, EnvConfig, make_task  # noqa: PLC0415 (lazy: keeps --help fast)

    config = EnvConfig(
        cameras=tuple(cameras) if render else (),
        image_size=size,
        region=region,  # type: ignore[arg-type]  # EnvConfig validates it and names the choices
        episode_length=100_000,  # the sweep, not the task's limit, decides when watching ends
    )
    return BenchtopEnv(make_task(task), config, render_mode="rgb_array" if render else None)


@dataclass(slots=True)
class SweepEpisode:
    """How one played sweep ended.

    Attributes:
        seed: The episode seed.
        steps: Control steps played.
        success: Whether the sweep happened to satisfy the task (it then stops early, as any episode does).
        stage: The last stage reached, or `""`.
    """

    seed: int
    steps: int = 0
    success: bool = False
    stage: str = ""


def sweep_episode(
    env: BenchtopEnv, seed: int, record: SweepEpisode | None = None
) -> Iterator[dict[str, Any]]:
    """Play the scripted sweep for one episode, yielding each observation (the reset one first).

    Args:
        env: From `make_view_env`.
        seed: Episode seed.
        record: Filled in with how the episode ended, as it plays.
    """
    from benchtop_sim.sweep import joint_sweep  # noqa: PLC0415

    record = SweepEpisode(seed) if record is None else record
    observation, _ = env.reset(seed=seed)
    yield observation
    for action in joint_sweep(fps=env.fps, start=observation["agent_pos"]):
        observation, _, terminated, truncated, info = env.step(action)
        record.steps += 1
        record.success = bool(info["is_success"])
        record.stage = str(info["stage"])
        yield observation
        if terminated or truncated:
            return


def tile(images: Sequence[npt.NDArray[np.uint8]], gap: int = 4) -> npt.NDArray[np.uint8]:
    """Place same-height images side by side with a thin dark gap between them.

    Raises:
        ValueError: If there are no images or their heights differ.
    """
    if not images:
        raise ValueError("tile: no images.")
    heights = {image.shape[0] for image in images}
    if len(heights) != 1:
        raise ValueError(f"tile: every image needs the same height, got {sorted(heights)}.")
    spacer = np.full((images[0].shape[0], gap, 3), 24, dtype=np.uint8)
    parts: list[npt.NDArray[np.uint8]] = []
    for image in images:
        parts.extend([spacer, image] if parts else [image])
    return np.concatenate(parts, axis=1)


def frames_of(
    observations: Iterator[dict[str, Any]], cameras: Sequence[str]
) -> Iterator[npt.NDArray[np.uint8]]:
    """One video frame per observation: the chosen cameras side by side."""
    for observation in observations:
        yield tile([observation["pixels"][camera] for camera in cameras])


def render_sweep_video(
    task: str,
    out: Path,
    *,
    seed: int,
    cameras: Sequence[str],
    size: tuple[int, int],
    region: str,
    on_frame: Callable[[], None] | None = None,
) -> tuple[VideoInfo, SweepEpisode]:
    """Render the sweep from `cameras` and write it as an MP4.

    Args:
        task: A registered task name.
        out: The video file to write (replaced if it exists).
        seed: Episode seed.
        cameras: Cameras, tiled left to right.
        size: `(height, width)` of each camera image.
        region: Workspace region of the initial state.
        on_frame: Called after each frame (progress).

    Returns:
        The video written and how the episode ended.

    Raises:
        ValueError: If an option is invalid.
        benchtop_sim.render.RenderingUnavailableError: If no OpenGL context can be created.
    """
    from benchtop_core.video import write_mp4  # noqa: PLC0415

    env = make_view_env(task, cameras=cameras, size=size, region=region)
    record = SweepEpisode(seed)
    try:

        def counted() -> Iterator[npt.NDArray[np.uint8]]:
            for frame in frames_of(sweep_episode(env, seed, record), cameras):
                yield frame
                if on_frame is not None:
                    on_frame()

        info = write_mp4(counted(), out, fps=env.fps)
    finally:
        env.close()
    return info, record


class _Viewer(Protocol):
    """The part of `mujoco.viewer.Handle` that `play_in_viewer` uses."""

    cam: Any

    def is_running(self) -> bool: ...
    def sync(self) -> None: ...
    def lock(self) -> Any: ...  # noqa: ANN401 (a threading lock; context manager)
    def close(self) -> None: ...


def play_in_viewer(
    env: BenchtopEnv,
    *,
    seed: int,
    launch: Callable[[Any, Any], _Viewer],
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    max_episodes: int | None = None,
) -> list[SweepEpisode]:
    """Play the sweep in an interactive viewer in real time, one episode per seed, until it is closed.

    Args:
        env: From `make_view_env(render=False)`.
        seed: Seed of the first episode; each next episode uses the next seed.
        launch: Opens the viewer on `(model, data)`, e.g. `mujoco.viewer.launch_passive`.
        clock: Seconds, monotonic.
        sleep: Waits that many seconds (keeps playback at the control rate).
        max_episodes: Stop after this many episodes (tests); `None` plays until the window is closed.

    Returns:
        One record per episode played.
    """
    played: list[SweepEpisode] = []
    period = 1.0 / env.fps
    viewer = launch(env.model, env.data)
    try:
        _frame_the_workspace(viewer)
        episode_seed = seed
        while viewer.is_running() and (max_episodes is None or len(played) < max_episodes):
            record = SweepEpisode(episode_seed)
            played.append(record)
            steps = sweep_episode(env, episode_seed, record)
            while viewer.is_running():
                started = clock()
                with viewer.lock():
                    if next(steps, None) is None:
                        break
                viewer.sync()
                sleep(max(0.0, period - (clock() - started)))
            episode_seed += 1
    finally:
        viewer.close()
    return played


def _frame_the_workspace(viewer: _Viewer) -> None:
    """Point the free camera at the arm and the table in front of it, from the front-right."""
    viewer.cam.lookat[:] = (0.15, 0.0, 0.08)
    viewer.cam.distance = 0.85
    viewer.cam.azimuth = 200.0
    viewer.cam.elevation = -25.0
