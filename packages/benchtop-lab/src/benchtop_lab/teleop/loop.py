# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The teleoperation loop behind `record_teleop`: apply inputs, step the episode, end and save it.

`Loop` holds one session's state (ready or recording, the running `EpisodeRun`, the last message); `drive`
polls the inputs, applies them, steps, shows and waits until the dataset is full or the operator quits. See
`benchtop_lab.teleop.record` for the rules an episode follows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from benchtop_lab.teleop.record import FPS, TeleopView, _check_seed, _tally, keeps

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pydantic import JsonValue

    from benchtop_core.compat import DatasetRecorder
    from benchtop_lab.teleop.inputs import InputSource
    from benchtop_lab.teleop.record import (
        EndReason,
        Phase,
        RealTimeClock,
        TeleopResult,
        TeleopSettings,
        Viewer,
    )
    from benchtop_sim.demo import EpisodeRun
    from benchtop_sim.teleop import CartesianTeleop

__all__ = ["Loop", "drive"]


@dataclass(slots=True)
class Loop:
    """The state of one teleoperation session: the phase, the running episode and the last message."""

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
        """Reset the scene for the next seed and wait for the start key."""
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
            self._episode_key()
        elif item == "discard":
            self._discard_key()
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

    def _episode_key(self) -> None:
        if self.phase == "ready":
            self.phase = "recording"
            self.message = f"Recording episode {self.result.saved + 1} (seed {self._run.seed})."
        elif self._run.frames > 0:  # a double tap (or auto-repeat) of the start key is not a stop
            self.end("operator")

    def _discard_key(self) -> None:
        if self.phase != "recording":
            return
        if self._run.frames == 0:
            self.phase = "ready"  # nothing recorded and nothing moved: the same seed waits again
            self.message = "Not started: press Enter (or Space) to record this seed."
        else:
            self.end("discarded")

    @property
    def _run(self) -> EpisodeRun:
        assert self.run is not None  # noqa: S101  (set by `ready` before any input)
        return self.run

    def step(self) -> None:
        """While recording: one control step, one frame; end the episode when the environment does."""
        if self.phase != "recording":
            return
        run = self._run
        action = self.controller.act(run.obs, run.info)
        if run.step(action, self.recorder.add_frame):
            self.end("success" if run.outcome == "success" else "time_limit")

    def end(self, reason: EndReason) -> None:
        """Save or leave out the running episode, then ready the next seed (unless the dataset is full)."""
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
        """What the live display shows now."""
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


def drive(
    loop: Loop,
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
