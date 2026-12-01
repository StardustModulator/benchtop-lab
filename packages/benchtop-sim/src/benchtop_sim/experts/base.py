# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Finite-state-machine base for scripted experts.

An expert maps `(observation, info)` to a joint action, the same inputs a learner's policy receives
(ARCHITECTURE §3). `FSMExpert` keeps the current phase. `PlaybackExpert` is the common case: at `reset`
it plans a script of Cartesian trajectories, and each phase plays one part of that script.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt

from benchtop_sim.experts.planner import CartesianPlanner, SegmentPlayback, Trajectory
from benchtop_sim.so101 import NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from benchtop_sim.kinematics import KinematicChain

__all__ = ["FSMExpert", "PlaybackExpert"]

Action = npt.NDArray[np.float32]
FloatArray = npt.NDArray[np.float64]


class FSMExpert(ABC):
    """A scripted policy whose behaviour is a named finite-state machine.

    `reset` returns to `start_phase`. `act` asks `tick` for an action and, optionally, the phase to
    enter next. The phase change happens after the action, and `on_enter` runs before the next `tick`.

    Subclasses set `start_phase` and `phases`, and implement `on_reset` and `tick`.

    Args:
        chain: Kinematic chain of the arm the expert drives. It is the robot's description (link
            lengths and the mount pose), not the simulator's live state.
        fps: Control rate, steps per second. Durations convert to steps with `steps_for`.
        object_names: Placeable objects whose poses `environment_state` lists, in scene order.

    Attributes:
        phase: The current phase, or `""` before the first `reset`.
        phase_step: Steps taken in the current phase since entering it.

    Raises:
        ValueError: If `fps` is not a positive finite number, or an object name is empty.
    """

    start_phase: ClassVar[str]
    phases: ClassVar[tuple[str, ...]]

    def __init__(self, chain: KinematicChain, *, fps: float, object_names: Sequence[str]) -> None:
        self.fps = _positive(fps, what=f"{type(self).__name__}: `fps`")
        self.chain = chain
        self.object_names = _names(object_names, what=type(self).__name__)
        if not getattr(self, "start_phase", "") or self.start_phase not in self.phases:
            raise TypeError(
                f"{type(self).__name__} must set start_phase to one of its phases "
                f"{getattr(self, 'phases', ())}."
            )
        self.planner = CartesianPlanner(chain)
        self.phase = ""
        self.phase_step = 0
        self._ready = False

    def steps_for(self, seconds: float) -> int:
        """How many control steps cover `seconds` at this expert's `fps`, at least one.

        Args:
            seconds: Duration, positive and finite.

        Returns:
            The rounded number of steps.

        Raises:
            ValueError: If `seconds` is not a positive finite duration, or it is shorter than one step.
        """
        duration = _positive(seconds, what=f"{type(self).__name__}: `seconds`")
        steps = round(duration * self.fps)
        if steps < 1:
            raise ValueError(
                f"{type(self).__name__}: {seconds} s is shorter than one control step at {self.fps:g} fps."
            )
        return steps

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Start an episode from its first observation. Call this after every `env.reset`.

        If planning raises, the expert stays unready: `act` refuses until a later `reset` succeeds, so a
        caller that skips the episode cannot play the previous episode's plan by mistake.

        Args:
            obs: The observation `env.reset` returned.
            info: The info dict `env.reset` returned.
        """
        self.phase = self.start_phase
        self.phase_step = 0
        # Not ready until planning succeeds: a failed reset must not leave the last episode's plan playing.
        self._ready = False
        self.on_reset(obs, info)
        self._ready = True

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> Action:
        """The next joint target, shape `(6,)` `float32`, in LeRobot units.

        Args:
            obs: The latest observation.
            info: The latest info dict (`is_success`, `stage`, `metrics`).

        Returns:
            An action for `env.step`.

        Raises:
            RuntimeError: If `reset` has not been called, or `tick` names a phase this expert does not have.
        """
        if not self._ready:
            raise RuntimeError(
                f"{type(self).__name__}.act() was called before reset(). "
                "Call reset(obs, info) with the observation from env.reset(seed=...)."
            )
        action, nxt = self.tick(obs, info)
        self.phase_step += 1
        if nxt is not None and nxt != self.phase:
            self._enter(nxt, obs, info)
        values = np.asarray(action, dtype=np.float32)
        if values.shape != (NUM_JOINTS,) or not np.all(np.isfinite(values)):
            raise RuntimeError(
                f"{type(self).__name__}.tick() must return {NUM_JOINTS} finite joint targets; "
                f"got shape {values.shape}."
            )
        return values.copy()

    def on_enter(self, phase: str, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Called when `tick` enters `phase`, before the next `tick`. The default does nothing."""
        del phase, obs, info

    @abstractmethod
    def on_reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Plan the episode from its first observation."""

    @abstractmethod
    def tick(self, obs: Mapping[str, object], info: Mapping[str, object]) -> tuple[npt.ArrayLike, str | None]:
        """Return the action for this step and the phase to enter next, or `None` to stay."""

    def _enter(self, phase: str, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        if phase not in self.phases:
            raise RuntimeError(f"{type(self).__name__} has no phase {phase!r}. Its phases are {self.phases}.")
        self.phase = phase
        self.phase_step = 0
        self.on_enter(phase, obs, info)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(phase={self.phase!r}, step={self.phase_step})"


def _positive(value: object, *, what: str) -> float:
    """A positive finite number, rejecting `bool` (which is an `int` at runtime)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be a positive finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{what} must be a positive finite number, got {value!r}.")
    return number


def _names(object_names: Sequence[str], *, what: str) -> tuple[str, ...]:
    raw: Sequence[object] = object_names
    names: list[str] = []
    for name in raw:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{what}: `object_names` must be non-empty strings, got {tuple(raw)!r}.")
        names.append(name)
    return tuple(names)


class PlaybackExpert(FSMExpert):
    """An expert that plans a whole script of trajectories at `reset` and plays it.

    Subclasses implement `script`, a list of `(phase, trajectory)` in the order they should run. The
    first phase must be `start_phase`. After the last segment the machine enters `hold_phase` and
    repeats the last action for the rest of the episode.

    Attributes:
        hold_phase: Phase that holds the last action. It must be one of `phases`.
    """

    hold_phase: ClassVar[str] = "hold"

    def __init__(self, chain: KinematicChain, *, fps: float, object_names: Sequence[str]) -> None:
        super().__init__(chain, fps=fps, object_names=object_names)
        self._play = SegmentPlayback([("pending", Trajectory(np.zeros((1, NUM_JOINTS))))])
        self._hold: FloatArray | None = None

    def on_reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Plan `script` from this observation and start at its first segment."""
        segments = self.script(obs, info)
        unknown = sorted({phase for phase, _ in segments} - set(self.phases))
        if unknown:
            raise RuntimeError(
                f"{type(self).__name__} script names phases {unknown}, which are not in {self.phases}."
            )
        self._play = SegmentPlayback(segments)
        if self._play.phase != self.start_phase:
            raise RuntimeError(
                f"{type(self).__name__} script starts at {self._play.phase!r}, not {self.start_phase!r}."
            )
        self._hold = None

    def tick(self, obs: Mapping[str, object], info: Mapping[str, object]) -> tuple[FloatArray, str | None]:
        """Play the next sample, and name the next phase when the segment changes.

        The sample can already belong to the next segment: `SegmentPlayback` advances before that
        sample. `FSMExpert.act` still takes the action in the current phase and enters the named phase
        afterwards, so `on_enter` runs before the following sample, not before this one.
        """
        del obs, info
        if self.phase == self.hold_phase:
            if self._hold is None:
                raise RuntimeError(f"{type(self).__name__} entered {self.hold_phase!r} with nothing to hold.")
            return self._hold, None
        action = self._play.pop()
        if self._play.finished:
            self._hold = action.copy()
            return action, self.hold_phase
        if self._play.phase != self.phase:
            return action, self._play.phase
        return action, None

    @abstractmethod
    def script(self, obs: Mapping[str, object], info: Mapping[str, object]) -> list[tuple[str, Trajectory]]:
        """The episode's segments, planned from the first observation."""
