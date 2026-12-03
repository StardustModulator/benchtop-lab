# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop teleop`'s loop: inputs → `CartesianTeleop` → `EpisodeRun` frames → `DatasetRecorder`.

This module only connects the packages (ADR-030's layering): the controller is `benchtop_sim.teleop`, an
episode is `benchtop_sim.demo.EpisodeRun` (the same frames and metadata as `benchtop demo`), and the dataset
is `benchtop_core.compat.DatasetRecorder` (checkpoints, resume, roll back).

An episode moves through two phases. **Ready**: the scene is reset for the next seed and nothing moves; the
`episode` key starts recording. **Recording**: every control step records one frame. The episode ends when the
task succeeds (always saved), when the time runs out or the operator presses `episode` again (saved only
with `keep_failures`), or when the operator discards it. Seeds follow `benchtop demo`'s rule: attempt `k`
uses train seed `first_seed + k`, saved or not, so a resumed recording continues with the next seed.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from benchtop_core.compat import DatasetRecorder
    from benchtop_lab.teleop.inputs import InputSource
    from benchtop_sim.demo import EpisodeRun, EpisodeSummary
    from benchtop_sim.teleop import CartesianTeleop, TeleopStatus

__all__ = [
    "EndReason",
    "Phase",
    "RealTimeClock",
    "TeleopResult",
    "TeleopSettings",
    "TeleopView",
    "Viewer",
    "record_teleop",
    "settings_config",
]

FPS: Final = 30
CONFIG_VERSION: Final = 1
"""Version of the settings stored in the recording log; bump it when their meaning changes."""

Phase = Literal["ready", "recording"]
EndReason = Literal["success", "time_limit", "operator", "discarded"]
"""Why an episode ended: the task succeeded, the time ran out, the operator ended it, or discarded it."""


@dataclass(frozen=True, slots=True)
class TeleopSettings:
    """What `benchtop teleop` records.

    Attributes:
        task: Task name, e.g. `reach`.
        episodes: Episodes the dataset should hold when done.
        cameras: Cameras to record, in order; empty for a state-only dataset.
        image_size: `(height, width)` of every camera, pixels.
        video: Store cameras as MP4 video (`True`) or PNG images.
        success_only: Save only episodes in which the task succeeded.
        region: Workspace region the episodes start in.
        first_seed: First `train` seed.
        episode_seconds: Time limit of one episode, seconds of simulation (people need longer than experts).
        checkpoint_every: Make the dataset durable after this many saved or dropped episodes.
        repo_id: LeRobot `repo_id` stored in the dataset.
    """

    task: str
    episodes: int = 5
    cameras: tuple[str, ...] = ("front", "wrist")
    image_size: tuple[int, int] = (128, 128)
    video: bool = True
    success_only: bool = True
    region: str = "in_distribution"
    first_seed: int = 0
    episode_seconds: float = 60.0
    checkpoint_every: int = 5
    repo_id: str = ""

    @property
    def episode_steps(self) -> int:
        """The time limit in control steps (30 per second)."""
        return max(1, round(self.episode_seconds * FPS))


def settings_config(settings: TeleopSettings) -> dict[str, JsonValue]:
    """The settings a resume must repeat (stored in the recording log; `episodes` may grow)."""
    from benchtop_sim import __version__ as sim_version  # noqa: PLC0415

    data = asdict(settings)
    for key in ("episodes", "checkpoint_every"):
        del data[key]
    data["cameras"] = list(settings.cameras)
    data["image_size"] = list(settings.image_size)
    return {"kind": "benchtop-teleop", "config_version": CONFIG_VERSION, "benchtop_sim": sim_version, **data}


@dataclass(slots=True)
class TeleopResult:
    """How a `record_teleop` run went (totals include earlier runs of a resumed recording).

    Attributes:
        root: The dataset folder.
        repo_id: The dataset's `repo_id`.
        saved: Episodes in the dataset.
        successes: Saved episodes in which the task succeeded.
        frames: Frames in the dataset.
        dropped: Episodes left out, by why they ended (`time_limit`, `operator`, `discarded`).
        tried: Seeds used in total.
        resumed_from: Episodes the dataset held when this run started.
        complete: Whether the dataset holds the target number of episodes.
        new_episodes: This run's episodes, in order, with why each ended and whether it was saved.
    """

    root: Path
    repo_id: str
    saved: int = 0
    successes: int = 0
    frames: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    tried: int = 0
    resumed_from: int = 0
    complete: bool = False
    new_episodes: list[tuple[EpisodeSummary, EndReason, bool]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready summary (for `benchtop teleop --json`)."""
        return {
            "dataset": str(self.root),
            "repo_id": self.repo_id,
            "complete": self.complete,
            "saved": self.saved,
            "successes": self.successes,
            "frames": self.frames,
            "tried": self.tried,
            "left_out": dict(sorted(self.dropped.items())),
            "resumed_from": self.resumed_from,
        }


@dataclass(frozen=True, slots=True)
class TeleopView:
    """Everything the live display shows, after each control step.

    Attributes:
        phase: `ready` (waiting for the start key) or `recording`.
        seed: The current episode's seed.
        step: Frames recorded in the current episode.
        limit: The episode's time limit, steps.
        instruction: The task instruction.
        status: The controller's target, command and limit flag.
        stage: The task's current stage (`env.stage`).
        message: The last thing that happened (`Saved episode 3 ...`), or an empty string.
        saved: Episodes saved so far (the dataset's size when this view was taken).
    """

    phase: Phase
    seed: int
    step: int
    limit: int
    instruction: str
    status: TeleopStatus
    stage: str
    message: str
    saved: int


class Viewer(Protocol):
    """A live window onto the simulation (MuJoCo's passive viewer)."""

    def sync(self) -> bool:
        """Show the current state; `False` once the window was closed."""
        ...

    def close(self) -> None:
        """Close the window."""
        ...


class RealTimeClock:
    """Paces the loop at `fps` steps per second; when a step runs late, the next one is not rushed."""

    def __init__(self, fps: int = FPS) -> None:
        self._period = 1.0 / fps
        self._next = time.perf_counter() + self._period

    def tick(self) -> None:
        """Sleep until the next step is due."""
        now = time.perf_counter()
        if self._next > now:
            time.sleep(self._next - now)
            self._next += self._period
        else:
            self._next = now + self._period


def keeps(summary: EpisodeSummary, reason: EndReason, settings: TeleopSettings) -> bool:
    """Whether an episode goes into the dataset: successes always, others only with `keep_failures`."""
    if reason == "discarded":
        return False
    return summary.success or not settings.success_only


def _tally(result: TeleopResult, recorder: DatasetRecorder) -> None:
    log = recorder.log
    result.saved = len(log.episodes)
    result.successes = sum(1 for ep in log.episodes if ep.get("success") is True)
    result.frames = sum(int(str(ep.get("frames", 0))) for ep in log.episodes)
    dropped: dict[str, int] = {}
    for ep in log.discarded:
        reason = str(ep.get("ended_by", "unknown"))
        dropped[reason] = dropped.get(reason, 0) + 1
    result.dropped = dropped
    result.tried = len(log.episodes) + len(log.discarded)


def make_env(settings: TeleopSettings) -> Any:  # noqa: ANN401  (BenchtopEnv; keeps benchtop_sim import lazy)
    """The environment `settings` describe, with object poses on and the teleop time limit.

    Raises:
        BenchtopError: If the task, camera, image size or region is invalid.
    """
    from benchtop_sim import BenchtopEnv, EnvConfig, make_task  # noqa: PLC0415

    try:
        config = EnvConfig(
            cameras=settings.cameras,
            image_size=settings.image_size,
            environment_state=True,
            episode_length=settings.episode_steps,
            region=settings.region,  # type: ignore[arg-type]  # EnvConfig validates it
        )
        return BenchtopEnv(make_task(settings.task), config)
    except (ValueError, KeyError) as exc:
        raise BenchtopError(
            f"Cannot build the {settings.task!r} environment for teleoperation.",
            cause=str(exc).strip("'\""),
            fix=f"benchtop envs show {settings.task}",
        ) from exc


def open_recorder(settings: TeleopSettings, root: Path) -> DatasetRecorder:
    """Resume the recording in `root`, or start one there (the environment is built once to learn features).

    Raises:
        BenchtopError: If the settings are invalid or `root` holds something else.
    """
    from benchtop_core.compat import DatasetRecorder, FeatureSpec  # noqa: PLC0415
    from benchtop_sim.demo import demo_features  # noqa: PLC0415

    config = settings_config(settings)
    if DatasetRecorder.exists(root):
        return DatasetRecorder.resume(root, config=config)
    env = make_env(settings)
    try:
        features = demo_features(env, video=settings.video)
        env.reset(seed=settings.first_seed)  # render once: no offscreen OpenGL fails before a folder exists
    finally:
        env.close()
    specs = {f.key: FeatureSpec(f.dtype, f.shape, f.names) for f in features}
    return DatasetRecorder.create(root, repo_id=settings.repo_id, fps=FPS, features=specs, config=config)


def _check_seed(settings: TeleopSettings, seed: int) -> None:
    from benchtop_sim import SeedSplits  # noqa: PLC0415

    train = SeedSplits().train(settings.task)
    if not train.start <= seed < train.stop:
        raise BenchtopError(
            f"Seed {seed} is not in the {settings.task!r} train split ({train.start}..{train.stop - 1}).",
            cause="demonstrations use train seeds only, so validation and exam seeds stay unseen.",
            fix="lower --first-seed.",
        )


@dataclass(slots=True)
class _Loop:
    settings: TeleopSettings
    recorder: DatasetRecorder
    env: Any
    controller: CartesianTeleop
    sources: Sequence[InputSource]
    result: TeleopResult
    run: EpisodeRun | None = None
    phase: Phase = "ready"
    message: str = ""
    since_checkpoint: int = 0

    def ready(self) -> None:
        from benchtop_sim.demo import EpisodeRun  # noqa: PLC0415

        seed = self.settings.first_seed + self.result.tried
        _check_seed(self.settings, seed)
        self.run = EpisodeRun(self.env, seed)
        self.controller.reset(self.run.obs, self.run.info)
        self.phase = "ready"

    def handle(self, item: object) -> bool:
        """Apply one input; `False` means quit."""
        from benchtop_sim.teleop import Jog, ToolDelta  # noqa: PLC0415

        if item == "quit":
            return False
        if item == "episode":
            if self.phase == "recording":
                self.end("operator")
            else:
                self.phase = "recording"
                self.message = f"Recording episode {self.result.saved + 1} (seed {self._run.seed})."
        elif item == "discard":
            if self.phase == "recording":
                self.end("discarded")
        elif item == "home":
            self.controller.home()
        elif item == "finer":
            self.controller.finer()
        elif item == "coarser":
            self.controller.coarser()
        elif self.phase == "ready":
            self.message = "Press Enter (or Space) to start recording; the arm moves once an episode runs."
        elif isinstance(item, Jog):
            self.controller.press(item)
        elif isinstance(item, ToolDelta):
            self.controller.nudge(item)
        return True

    @property
    def _run(self) -> EpisodeRun:
        assert self.run is not None  # noqa: S101  (set by `ready` before any input)
        return self.run

    def step(self) -> None:
        if self.phase != "recording":
            return
        run = self._run
        action = self.controller.act(run.obs, run.info)
        if run.step(action, self.recorder.add_frame):
            self.end("success" if run.outcome == "success" else "time_limit")

    def end(self, reason: EndReason) -> None:
        run = self._run
        summary = run.summary()
        metadata: dict[str, JsonValue] = {
            **summary.to_json(),
            "ended_by": reason,
            "input": "+".join(source.name for source in self.sources),
        }
        kept = keeps(summary, reason, self.settings)
        if kept:
            self.recorder.save_episode(metadata)
        else:
            self.recorder.discard_episode(metadata)
        _tally(self.result, self.recorder)
        self.result.new_episodes.append((summary, reason, kept))
        seconds = summary.frames / FPS
        what = {
            "success": "succeeded",
            "time_limit": "ran out of time",
            "operator": "ended",
            "discarded": "discarded",
        }[reason]
        verdict = "saved" if kept else "left out"
        self.message = f"Seed {summary.seed} {what} after {seconds:.1f} s: {verdict}."
        self.since_checkpoint += 1
        if self.result.saved < self.settings.episodes:
            if self.since_checkpoint >= self.settings.checkpoint_every:
                self.recorder.checkpoint()
                self.since_checkpoint = 0
            self.ready()

    def view(self) -> TeleopView:
        run = self._run
        return TeleopView(
            phase=self.phase,
            seed=run.seed,
            step=run.frames,
            limit=self.settings.episode_steps,
            instruction=run.task,
            status=self.controller.status,
            stage=str(self.env.stage),
            message=self.message,
            saved=self.result.saved,
        )


def record_teleop(
    settings: TeleopSettings,
    root: Path,
    sources: Sequence[InputSource],
    *,
    clock: RealTimeClock | None = None,
    viewer: Callable[[Any], Viewer | None] | None = None,
    on_update: Callable[[TeleopView], None] | None = None,
) -> TeleopResult:
    """Teleoperate until the dataset in `root` holds `settings.episodes` episodes or the operator quits.

    Quitting (the `quit` key, closing the viewer, Ctrl-C) keeps every saved episode and drops the one being
    recorded; the same call resumes.

    Args:
        settings: What to record.
        root: The dataset folder (created, or resumed when it holds a teleop recording).
        sources: Input devices, polled in order every step.
        clock: Paces the loop in real time; `None` runs as fast as possible (scripted inputs, tests).
        viewer: Opens a live window for the environment (or returns `None`).
        on_update: Called after every control step with what the display shows.

    Returns:
        The totals; `complete` tells whether the target was reached.

    Raises:
        BenchtopError: If the recording cannot start or resume, or a seed would leave the `train` split.
    """
    from benchtop_sim import so101_chain  # noqa: PLC0415
    from benchtop_sim.teleop import CartesianTeleop  # noqa: PLC0415

    _check_seed(settings, settings.first_seed)
    recorder = open_recorder(settings, root)
    result = TeleopResult(root=root, repo_id=recorder.repo_id)
    with recorder:
        _tally(result, recorder)
        result.resumed_from = result.saved
        if result.saved < settings.episodes:
            env = make_env(settings)
            window = viewer(env) if viewer is not None else None
            try:
                loop = _Loop(
                    settings, recorder, env, CartesianTeleop(so101_chain(env.model), fps=FPS), sources, result
                )
                loop.ready()
                _drive(loop, sources, clock, window, on_update)
            finally:
                if window is not None:
                    window.close()
                env.close()
        result.complete = result.saved >= settings.episodes
        recorder.close(complete=result.complete)
    return result


def _drive(
    loop: _Loop,
    sources: Sequence[InputSource],
    clock: RealTimeClock | None,
    window: Viewer | None,
    on_update: Callable[[TeleopView], None] | None,
) -> None:
    """Poll, apply, step, show, wait: until the target is reached or the operator quits."""
    while loop.result.saved < loop.settings.episodes:
        steps = loop.controller.status.steps
        for source in sources:
            for item in source.poll(steps):
                if not loop.handle(item):
                    return
                if loop.result.saved >= loop.settings.episodes:
                    return
        loop.step()
        if loop.result.saved >= loop.settings.episodes:
            return
        if window is not None and not window.sync():
            return
        if on_update is not None:
            on_update(loop.view())
        if clock is not None:
            clock.tick()
