# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6 chapter 1: three scripted "listeners" that move the cubes perfectly but hear the instruction badly.

Each one drives the arm with the `sort` scripted expert, which grasps and places reliably from the object
poses. The only thing that differs is what the policy *hears*: `hear(instruction)` returns the sentence the
expert acts on. So every difference in their report cards comes from language, not from motor skill.

- `Deaf` ignores the words and always moves the red cube (a policy trained without language, or one whose
  language input is drowned out, settles on one habit like this).
- `Swapped` hears every word right except green and blue, which it swaps (a colour-grounding mistake).
- `Parrot` knows only the 16 exact training sentences; any other wording falls back to the red habit (a
  policy that memorised the templates instead of grounding the colour word).

Grade them from the project folder (chapter 1 shows the output):

    PYTHONPATH=. uv run benchtop grade warmup.yaml -p deaf=listeners:Deaf -p swapped=listeners:Swapped \
        -p parrot=listeners:Parrot -p expert=expert --no-videos --out outputs/warmup
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar

from benchtop_sim.experts import SortExpert
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.tasks.sort import SORT_COLOURS, SORT_INSTRUCTIONS

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv

__all__ = ["Deaf", "Listener", "Parrot", "Swapped"]

_HABIT = "Put the red cube in the box."
"""What a policy with no usable language input does: its one habit."""


class Listener:
    """The `sort` expert, acting on what `hear` makes of the episode's instruction.

    The grader constructs it with no arguments, calls `bind(env)` once per worker, then `reset` and `act`
    every episode. Subclasses override `hear`.
    """

    def __init__(self) -> None:
        self._expert: SortExpert | None = None

    def hear(self, instruction: str) -> str:
        """The sentence the expert acts on. The base class hears every instruction exactly."""
        return instruction

    def bind(self, env: BenchtopEnv) -> None:
        """Build the scripted expert for this worker's environment."""
        names = tuple(obj.name for obj in env.task_def.scene_spec().objects if obj.placeable)
        self._expert = SortExpert(
            so101_chain(env.model),
            fps=env.config.fps,
            object_names=names,
            instruction=lambda: self.hear(env.task_description),
        )

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Plan the episode: read the instruction (through `hear`) and the cube poses."""
        self._require().reset(obs, info)

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """One joint-position target, in degrees, from the expert."""
        return self._require().act(obs, info)

    def _require(self) -> SortExpert:
        if self._expert is None:
            msg = "Listener.bind(env) was not called; grade it with `benchtop grade`, which binds it."
            raise RuntimeError(msg)
        return self._expert


class Deaf(Listener):
    """Ignores the instruction: always moves the red cube."""

    def hear(self, instruction: str) -> str:
        """Its habit, whatever was said."""
        del instruction
        return _HABIT


class Swapped(Listener):
    """Hears green as blue and blue as green; red and yellow are right."""

    _SWAP: ClassVar[dict[str, str]] = {"green": "blue", "blue": "green"}

    def hear(self, instruction: str) -> str:
        """The instruction with green and blue exchanged."""
        return re.sub(r"\b(green|blue)\b", lambda word: self._SWAP[word.group(1)], instruction)


class Parrot(Listener):
    """Understands only the 16 training sentences, word for word; anything else gets the red habit."""

    _KNOWN: ClassVar[frozenset[str]] = frozenset(
        template.format(colour=colour) for template in SORT_INSTRUCTIONS for colour in SORT_COLOURS
    )

    def hear(self, instruction: str) -> str:
        """The instruction if it is one it was trained on, else its habit."""
        return instruction if instruction in self._KNOWN else _HABIT
