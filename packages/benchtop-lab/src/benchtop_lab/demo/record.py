# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop demo`'s loop: scripted-expert episodes from `benchtop_sim.demo` into a `DatasetRecorder`.

This module only connects the two packages; recording an episode is `benchtop_sim.demo.record_episode` and
writing the dataset (checkpoints, resume, roll back) is `benchtop_core.compat.DatasetRecorder`.

Seeds come from the task's `train` split in order, from `first_seed`: seed `first_seed + k` is the `k`-th
episode tried, whether it was saved or left out, so a resumed recording continues with the next seed and the
same command always produces the same dataset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Final

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pydantic import JsonValue

    from benchtop_core.compat import DatasetRecorder
    from benchtop_sim.demo import EpisodeSummary

__all__ = ["DemoResult", "DemoSettings", "default_max_attempts", "keeps", "record_demos", "settings_config"]

CONFIG_VERSION: Final = 1
"""Version of the settings stored in the recording log; bump it when their meaning changes."""


def default_max_attempts(episodes: int) -> int:
    """How many seeds to try for `episodes` saved episodes: twice as many, plus ten (experts are ≥ 95%)."""
    return 2 * episodes + 10


@dataclass(frozen=True, slots=True)
class DemoSettings:
    """What `benchtop demo` records.

    Attributes:
        task: Task name, e.g. `pick_place`.
        episodes: Number of episodes the dataset should hold when done.
        cameras: Cameras to record, in order; empty for a state-only dataset.
        image_size: `(height, width)` of every camera, pixels.
        video: Store cameras as MP4 video (`True`) or PNG images.
        success_only: Save only episodes in which the task succeeded.
        region: Workspace region the episodes start in.
        first_seed: First `train` seed to try.
        max_attempts: Most seeds to try in total (saved plus left out), resumes included.
        checkpoint_every: Make the dataset durable after this many tried episodes.
        repo_id: LeRobot `repo_id` stored in the dataset.
        noise_deg: Disturbance of the executed arm targets, degrees (standard deviation; 0 records the expert
            undisturbed). The frames keep the expert's clean targets (`benchtop_sim.demo_noise`).
        noise_correlation: Step-to-step correlation of the disturbance, in [0, 1).
    """

    task: str
    episodes: int
    cameras: tuple[str, ...] = ("front", "wrist")
    image_size: tuple[int, int] = (128, 128)
    video: bool = True
    success_only: bool = True
    region: str = "in_distribution"
    first_seed: int = 0
    max_attempts: int | None = None
    checkpoint_every: int = 10
    repo_id: str = ""
    noise_deg: float = 0.0
    noise_correlation: float = 0.9

    @property
    def attempts_cap(self) -> int:
        """`max_attempts`, or its default for `episodes`."""
        return self.max_attempts if self.max_attempts is not None else default_max_attempts(self.episodes)


def settings_config(settings: DemoSettings) -> dict[str, JsonValue]:
    """The settings a resume must repeat (stored in the recording log).

    `episodes`, `max_attempts` and `checkpoint_every` are left out: a dataset can grow, and how often it is
    checkpointed does not change its content. The noise settings are left out when there is no noise, so an
    undisturbed recording's settings are the same as before the option existed.
    """
    from benchtop_sim import __version__ as sim_version  # noqa: PLC0415

    data = asdict(settings)
    for key in ("episodes", "max_attempts", "checkpoint_every"):
        del data[key]
    if settings.noise_deg == 0.0:
        del data["noise_deg"], data["noise_correlation"]
    data["cameras"] = list(settings.cameras)
    data["image_size"] = list(settings.image_size)
    return {"kind": "benchtop-demo", "config_version": CONFIG_VERSION, "benchtop_sim": sim_version, **data}


@dataclass(slots=True)
class DemoResult:
    """How a `record_demos` run went (the totals include earlier runs of a resumed recording).

    Attributes:
        root: The dataset folder.
        repo_id: The dataset's `repo_id`.
        saved: Episodes in the dataset.
        successes: Saved episodes in which the task succeeded (all of them unless failures are kept).
        frames: Frames in the dataset.
        failed: Episodes left out because the task did not succeed in time.
        expert_errors: Episodes left out because the expert gave up (`ExpertError`), with their seeds.
        tried: Seeds tried in total.
        resumed_from: Episodes the dataset already held when this run started (`0` for a new one).
        complete: Whether the dataset holds `episodes` episodes.
        routes: For `obstacle_place`, saved episodes per route (`left`, `right`, `none`).
        new_summaries: Every episode this run recorded, in order.
    """

    root: Path
    repo_id: str
    saved: int = 0
    successes: int = 0
    frames: int = 0
    failed: int = 0
    expert_errors: list[int] = field(default_factory=list)
    tried: int = 0
    resumed_from: int = 0
    complete: bool = False
    routes: dict[str, int] = field(default_factory=dict)
    new_summaries: list[EpisodeSummary] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready summary (for `benchtop demo --json`)."""
        return {
            "dataset": str(self.root),
            "repo_id": self.repo_id,
            "complete": self.complete,
            "saved": self.saved,
            "successes": self.successes,
            "frames": self.frames,
            "tried": self.tried,
            "left_out": {"failed": self.failed, "expert_error": len(self.expert_errors)},
            "expert_error_seeds": list(self.expert_errors),
            "resumed_from": self.resumed_from,
            "routes": dict(self.routes),
        }


def keeps(summary: EpisodeSummary, settings: DemoSettings) -> bool:
    """Whether an episode goes into the dataset: successes always, time-outs only when failures are kept.

    An `expert_error` episode never does: the expert stopped it, so it is not a complete demonstration.
    """
    return summary.success or (not settings.success_only and summary.outcome == "failure")


def _tally(result: DemoResult, recorder: DatasetRecorder) -> None:
    """Recount the totals from the recording log (the source of truth across resumes)."""
    log = recorder.log
    result.saved = len(log.episodes)
    result.successes = sum(1 for ep in log.episodes if ep.get("success") is True)
    result.frames = sum(int(str(ep.get("frames", 0))) for ep in log.episodes)
    result.failed = sum(1 for ep in log.discarded if ep.get("outcome") == "failure")
    result.expert_errors = [
        int(str(ep["seed"])) for ep in log.discarded if ep.get("outcome") == "expert_error"
    ]
    result.tried = len(log.episodes) + len(log.discarded)
    routes: dict[str, int] = {}
    for ep in log.episodes:
        route = ep.get("route")
        if isinstance(route, str):
            routes[route] = routes.get(route, 0) + 1
    result.routes = routes


def open_recorder(settings: DemoSettings, root: Path) -> DatasetRecorder:
    """Resume the recording in `root`, or start one there; build the environment only to learn the features.

    Raises:
        BenchtopError: If the task has no expert, the settings are invalid, or `root` holds something else.
    """
    from benchtop_core.compat import DatasetRecorder, FeatureSpec  # noqa: PLC0415
    from benchtop_sim import ExpertError, make_expert  # noqa: PLC0415
    from benchtop_sim.demo import demo_features  # noqa: PLC0415

    config = settings_config(settings)
    if DatasetRecorder.exists(root):
        return DatasetRecorder.resume(root, config=config)
    env = make_env(settings)
    try:
        features = demo_features(env, video=settings.video)
        make_expert(env)
        # Render once now (cameras open lazily), so a machine without offscreen OpenGL fails before a dataset
        # folder exists rather than leaving an empty recording behind.
        env.reset(seed=settings.first_seed)
    except ExpertError as exc:
        detail = str(exc).split(" Next:", 1)[0]
        raise BenchtopError(
            f"There is no scripted expert for {settings.task!r} yet.",
            cause=detail,
            fix="record a task that has one, e.g. benchtop demo pick_lift",
        ) from exc
    finally:
        env.close()
    specs = {f.key: FeatureSpec(f.dtype, f.shape, f.names) for f in features}
    return DatasetRecorder.create(root, repo_id=settings.repo_id, fps=30, features=specs, config=config)


def make_env(settings: DemoSettings) -> Any:  # noqa: ANN401  (BenchtopEnv; keeps benchtop_sim import lazy)
    """The environment `settings` describe, with object poses on (experts read them).

    Raises:
        BenchtopError: If the task, camera, image size or region is invalid.
    """
    from benchtop_sim import BenchtopEnv, EnvConfig, make_task  # noqa: PLC0415

    try:
        config = EnvConfig(
            cameras=settings.cameras,
            image_size=settings.image_size,
            environment_state=True,
            region=settings.region,  # type: ignore[arg-type]  # EnvConfig validates it
        )
        return BenchtopEnv(make_task(settings.task), config)
    except (ValueError, KeyError) as exc:
        raise BenchtopError(
            f"Cannot build the {settings.task!r} environment for the demo.",
            cause=str(exc).strip("'\""),
            fix=f"benchtop envs show {settings.task}",
        ) from exc


def record_demos(
    settings: DemoSettings,
    root: Path,
    *,
    on_episode: Callable[[EpisodeSummary, DemoResult], None] | None = None,
    on_start: Callable[[DemoResult], None] | None = None,
) -> DemoResult:
    """Record until the dataset in `root` holds `settings.episodes` episodes or the attempts run out.

    Interrupting (Ctrl-C) or an error keeps every saved episode: the recorder checkpoints on the way out, and
    the same call resumes.

    Args:
        settings: What to record.
        root: The dataset folder (created, or resumed when it holds a recording).
        on_episode: Called after each episode with its summary and the running totals.
        on_start: Called once the dataset is open, with the totals so far (non-zero when resuming).

    Returns:
        The totals; `complete` tells whether the target was reached.

    Raises:
        BenchtopError: If the recording cannot start or resume, or the seeds would leave the `train` split.
    """
    from benchtop_sim import SeedSplits, make_expert  # noqa: PLC0415
    from benchtop_sim.demo import record_episode  # noqa: PLC0415
    from benchtop_sim.demo_noise import ActionNoise  # noqa: PLC0415

    noise = ActionNoise(std_deg=settings.noise_deg, correlation=settings.noise_correlation)

    train = SeedSplits().train(settings.task)
    last = settings.first_seed + settings.attempts_cap - 1
    if settings.first_seed < train.start or last >= train.stop:
        raise BenchtopError(
            f"Seeds {settings.first_seed}..{last} are not all in the {settings.task!r} train split "
            f"({train.start}..{train.stop - 1}).",
            cause="demonstrations use train seeds only, so validation and exam seeds stay unseen.",
            fix="lower --first-seed or --max-attempts.",
        )
    recorder = open_recorder(settings, root)
    result = DemoResult(root=root, repo_id=recorder.repo_id)
    with recorder:
        _tally(result, recorder)
        result.resumed_from = result.saved
        if on_start is not None:
            on_start(result)
        if result.saved >= settings.episodes:
            result.complete = True
            recorder.close(complete=True)
            return result
        env = make_env(settings)
        try:
            expert = make_expert(env)
            since_checkpoint = 0
            while result.saved < settings.episodes and result.tried < settings.attempts_cap:
                seed = settings.first_seed + result.tried
                summary = record_episode(env, expert, seed, recorder.add_frame, noise=noise)
                if keeps(summary, settings):
                    recorder.save_episode(summary.to_json())
                else:
                    recorder.discard_episode(summary.to_json())
                _tally(result, recorder)
                result.new_summaries.append(summary)
                if on_episode is not None:
                    on_episode(summary, result)
                since_checkpoint += 1
                if since_checkpoint >= settings.checkpoint_every and result.saved < settings.episodes:
                    recorder.checkpoint()
                    since_checkpoint = 0
        finally:
            env.close()
        result.complete = result.saved >= settings.episodes
        recorder.close(complete=result.complete)
    return result
