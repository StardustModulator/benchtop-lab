# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Run a task's scripted expert for `benchtop envs expert-report`, and replay chosen seeds as videos.

The episodes run on seeds `seed, seed + 1, ...` in one environment with object poses in the observation and
no cameras. Videos replay a seed with cameras on: physics never reads the cameras, so a replayed seed ends
the same way, and `EpisodeVideo.matches` checks that it did.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from benchtop_lab.envs.expert_report import ExpertEpisode, ExpertReport

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt

    from benchtop_core.video import VideoInfo
    from benchtop_sim import BenchtopEnv
    from benchtop_sim.experts import FSMExpert

__all__ = ["EpisodeVideo", "make_expert_env", "record_videos", "run_expert_report", "video_seeds"]


def make_expert_env(
    task: str,
    *,
    region: str,
    cameras: Sequence[str] = (),
    size: tuple[int, int] = (240, 320),
) -> BenchtopEnv:
    """The environment the report runs: the task's defaults with object poses in the observation.

    Raises:
        ValueError: If the task, the region, a camera or the size is invalid.
    """
    from benchtop_sim import BenchtopEnv, EnvConfig, make_task  # noqa: PLC0415 (lazy: keeps --help fast)

    config = EnvConfig(
        cameras=tuple(cameras),
        image_size=size,
        environment_state=True,
        region=region,  # type: ignore[arg-type]  # EnvConfig validates it and names the choices
    )
    return BenchtopEnv(make_task(task), config, render_mode="rgb_array" if cameras else None)


def _episode(
    env: BenchtopEnv, expert: FSMExpert, seed: int
) -> Generator[Mapping[str, Any], None, ExpertEpisode]:
    """Run one episode of `expert`: yield every observation, return the summary."""
    from benchtop_sim.experts import ExpertError, ObstaclePlaceExpert  # noqa: PLC0415
    from benchtop_sim.route import route_name  # noqa: PLC0415

    obs, info = env.reset(seed=seed)
    yield obs
    steps, outcome, error = 0, "failure", None
    metrics: dict[str, float] = {}
    planned: str | None = None
    try:
        expert.reset(obs, info)
        planned = (expert.route or None) if isinstance(expert, ObstaclePlaceExpert) else None
        while True:
            obs, _reward, terminated, truncated, info = env.step(expert.act(obs, info))
            steps += 1
            yield obs
            metrics = {name: float(value) for name, value in info["metrics"].items()}
            if terminated or truncated:
                outcome = "success" if terminated else "failure"
                break
    except ExpertError as exc:
        outcome, error = "expert_error", str(exc)
    return ExpertEpisode(
        seed=seed,
        outcome=outcome,  # type: ignore[arg-type]  # one of the three literals above
        steps=steps,
        stage=str(info.get("stage") or ""),
        metrics=metrics,
        planned_route=planned,
        route=route_name(metrics["route"]) if "route" in metrics else None,
        error=error,
    )


def _play(env: BenchtopEnv, expert: FSMExpert, seed: int) -> ExpertEpisode:
    """Run one episode without looking at the observations."""
    steps = _episode(env, expert, seed)
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            episode: ExpertEpisode = stop.value
            return episode


def _frames(
    steps: Generator[Mapping[str, Any], None, ExpertEpisode], cameras: Sequence[str], out: list[ExpertEpisode]
) -> Iterator[npt.NDArray[np.uint8]]:
    """One video frame per observation (the cameras side by side); the summary is appended to `out`."""
    from benchtop_lab.envs.view import tile  # noqa: PLC0415

    while True:
        try:
            obs = next(steps)
        except StopIteration as stop:
            out.append(stop.value)
            return
        yield tile([obs["pixels"][camera] for camera in cameras])


def run_expert_report(
    task: str,
    *,
    episodes: int,
    seed: int = 0,
    region: str = "in_distribution",
    on_episode: Callable[[ExpertEpisode], None] | None = None,
) -> ExpertReport:
    """Run the task's scripted expert on seeds `seed, seed + 1, ...` and collect the report.

    Args:
        task: A task with a scripted expert (`benchtop_sim.experts.EXPERT_TASKS`).
        episodes: How many episodes, at least one.
        seed: The first episode seed.
        region: `in_distribution` or `extrapolation`.
        on_episode: Called after each episode (progress).

    Returns:
        The report.

    Raises:
        ValueError: If `episodes` is not positive, a seed of the run is invalid, or the task or region is
            unknown.
        benchtop_sim.experts.ExpertError: If the task has no scripted expert.
    """
    from benchtop_sim.experts import make_expert  # noqa: PLC0415
    from benchtop_sim.rng import check_seed  # noqa: PLC0415

    count: object = episodes
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"run_expert_report: `episodes` must be a positive integer, got {episodes!r}.")
    try:
        check_seed(seed)
        check_seed(seed + episodes - 1)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"run_expert_report: seeds {seed!r} to {seed!r} + {episodes - 1} are not all valid. {error}"
        ) from error
    env = make_expert_env(task, region=region)
    try:
        expert = make_expert(env)
        played: list[ExpertEpisode] = []
        for index in range(episodes):
            episode = _play(env, expert, seed + index)
            played.append(episode)
            if on_episode is not None:
                on_episode(episode)
        return ExpertReport(
            task=task,
            region=region,
            fps=env.fps,
            episode_length=env.config.episode_length or env.task_def.episode_length,
            stages=tuple(env.task_def.stages),
            episodes=tuple(played),
        )
    finally:
        env.close()


def video_seeds(report: ExpertReport, *, max_failures: int) -> list[int]:
    """The seeds worth watching: up to `max_failures` failures, then the first success as a reference.

    For a task with routes, the first success of each route is the reference, so both modes can be seen.
    """
    chosen = [episode.seed for episode in report.failures[: max(0, max_failures)]]
    seen_routes: set[str | None] = set()
    for episode in report.episodes:
        if episode.success and episode.route not in seen_routes:
            seen_routes.add(episode.route)
            chosen.append(episode.seed)
    return sorted(set(chosen))


@dataclass(frozen=True, slots=True)
class EpisodeVideo:
    """A replayed episode written as a video.

    Attributes:
        seed: Episode seed.
        path: The MP4 file.
        info: What was encoded.
        episode: The replay's own summary.
        matches: Whether the replay ended as the report's episode did (outcome, steps and stage).
    """

    seed: int
    path: Path
    info: VideoInfo
    episode: ExpertEpisode
    matches: bool


def record_videos(
    report: ExpertReport,
    seeds: Sequence[int],
    folder: Path,
    *,
    cameras: Sequence[str] = ("front", "wrist"),
    size: tuple[int, int] = (240, 320),
    on_video: Callable[[EpisodeVideo], None] | None = None,
) -> list[EpisodeVideo]:
    """Replay `seeds` with cameras on and write `<task>-seed<seed>-<outcome>.mp4` files into `folder`.

    Args:
        report: The report the seeds come from (task, region and the expected outcomes).
        seeds: Seeds to replay; each must be one of the report's.
        folder: An existing folder; files with the same names are replaced.
        cameras: Cameras, tiled left to right.
        size: `(height, width)` of each camera image.
        on_video: Called after each video (progress).

    Returns:
        One entry per seed, in order.

    Raises:
        ValueError: If a seed is not in the report, or a camera or the size is invalid.
        benchtop_sim.render.RenderingUnavailableError: If no OpenGL context can be created.
    """
    from benchtop_core.video import write_mp4  # noqa: PLC0415
    from benchtop_sim.experts import make_expert  # noqa: PLC0415

    by_seed = {episode.seed: episode for episode in report.episodes}
    missing = [seed for seed in seeds if seed not in by_seed]
    if missing:
        raise ValueError(f"record_videos: seeds {missing} are not in the report (seeds {report.seeds[0]}+).")
    env = make_expert_env(report.task, region=report.region, cameras=cameras, size=size)
    videos: list[EpisodeVideo] = []
    try:
        expert = make_expert(env)
        for seed in seeds:
            expected = by_seed[seed]
            path = folder / f"{report.task}-seed{seed}-{expected.outcome.replace('_', '-')}.mp4"
            ended: list[ExpertEpisode] = []
            info = write_mp4(_frames(_episode(env, expert, seed), cameras, ended), path, fps=env.fps)
            replay = ended[0]
            same = _ending(replay) == _ending(expected)
            video = EpisodeVideo(seed=seed, path=path, info=info, episode=replay, matches=same)
            videos.append(video)
            if on_video is not None:
                on_video(video)
    finally:
        env.close()
    return videos


def _ending(episode: ExpertEpisode) -> tuple[str, int, str]:
    """How an episode ended: what a faithful replay must reproduce."""
    return episode.outcome, episode.steps, episode.stage
