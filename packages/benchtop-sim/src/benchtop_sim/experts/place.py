# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted experts for `pick_place` and `sort`: put a cube in the box.

Both read the cube and box poses from `environment_state` and play the `CarryExpert` script: grasp the
cube, carry it at 5.8 cm, turn the jaws to the box walls, lower to 4.4 cm over the box centre and let go.
The grasp takes the cube faces nearest the radial direction unless the box is close behind the cube along
that axis; then it takes the other pair, so the open moving jaw does not hit a box wall (ADR-023).

`sort` names its cube only in the instruction. `SortExpert` reads that text, the same input a language
policy receives (LeRobot's `task`), and finds the one colour word in it; it never asks the task which cube
was drawn. `make_expert` hands it `env.task_description`.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Final

from benchtop_sim.experts.carry import CarryExpert, CarryPlan
from benchtop_sim.experts.errors import ExpertError
from benchtop_sim.experts.frames import clear_heading, jaw_heading
from benchtop_sim.experts.observe import ObservedObject, read_objects
from benchtop_sim.tasks._box import BOX
from benchtop_sim.tasks.pick_lift import PICK_CUBE
from benchtop_sim.tasks.sort import SORT_COLOURS, SORT_CUBES

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from benchtop_sim.experts.carry import CarryTiming
    from benchtop_sim.kinematics import KinematicChain

__all__ = ["PickPlaceExpert", "SortExpert", "named_colour"]

_PICK_PLACE_OBJECTS: Final[tuple[str, ...]] = (PICK_CUBE.name, BOX.name)
_SORT_OBJECTS: Final[tuple[str, ...]] = (*(SORT_CUBES[colour].name for colour in SORT_COLOURS), BOX.name)
_COLOUR_WORD: Final = re.compile(r"\b(" + "|".join(SORT_COLOURS) + r")\b", re.IGNORECASE)


def named_colour(instruction: str) -> str:
    """The one `sort` colour word an instruction names.

    Args:
        instruction: The episode's instruction, a `train` template or a `held_out` paraphrase.

    Returns:
        `"red"`, `"green"`, `"blue"` or `"yellow"`.

    Raises:
        ExpertError: If the text names no colour, or more than one.

    Examples:
        >>> named_colour("Put the blue cube in the box.")
        'blue'
        >>> named_colour("Find the Yellow one and set it inside the tray.")
        'yellow'
    """
    found = sorted({str(match).lower() for match in _COLOUR_WORD.findall(instruction)})
    if len(found) != 1:
        what = "no colour" if not found else f"several colours ({', '.join(found)})"
        raise ExpertError(
            f"The sort instruction {instruction!r} names {what}, so the expert cannot tell which cube to "
            f"move. A sort instruction names exactly one of {', '.join(SORT_COLOURS)}. "
            "Next: build the expert with make_expert(env), which reads env.task_description."
        )
    return found[0]


def _box_plan(cube: ObservedObject, box: ObservedObject) -> CarryPlan:
    """Grasp `cube` clear of the box and release it over the box centre, jaws turned to its walls."""
    box_xy = (float(box.position[0]), float(box.position[1]))
    return CarryPlan(
        pick_xy=(float(cube.position[0]), float(cube.position[1])),
        grasp_heading=clear_heading(cube.yaw, cube.position[:2], box.position[:2]),
        place_xy=box_xy,
        place_heading=jaw_heading(box.yaw, math.atan2(box_xy[1], box_xy[0])),
    )


class PickPlaceExpert(CarryExpert):
    """Put the observed cube in the observed box (see the module docstring).

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: Must be `("cube", "box")`.
        carry_height_m: Tool-centre height while carrying, metres.
        release_height_m: Tool-centre height when the jaws open over the box, metres.
        timing: Durations of the parts of the script.

    Raises:
        ValueError: If `object_names` is wrong or a height is invalid.
    """

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: float,
        object_names: Sequence[str],
        carry_height_m: float = 0.058,
        release_height_m: float = 0.044,
        timing: CarryTiming | None = None,
    ) -> None:
        super().__init__(
            chain,
            fps=fps,
            object_names=object_names,
            carry_height_m=carry_height_m,
            release_height_m=release_height_m,
            timing=timing,
        )
        _expect(self, _PICK_PLACE_OBJECTS)

    def plan_carry(self, obs: Mapping[str, object], info: Mapping[str, object]) -> CarryPlan:
        """Grasp the cube and release it over the box, from the first observation."""
        del info
        poses = read_objects(obs, self.object_names)
        return _box_plan(poses[PICK_CUBE.name], poses[BOX.name])


class SortExpert(CarryExpert):
    """Put the cube the instruction names in the box, and leave the others alone.

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: Must be the four `sort` cubes in scene order, then `"box"`.
        instruction: Returns the current episode's instruction; it is read once at every `reset`.
            `make_expert` passes `lambda: env.task_description`.
        carry_height_m: Tool-centre height while carrying, metres. At 5.8 cm the held cube clears the
            other cubes (3 cm tall).
        release_height_m: Tool-centre height when the jaws open over the box, metres.
        timing: Durations of the parts of the script.

    Attributes:
        target: Colour word of the cube this episode moves (`""` before the first `reset`).

    Raises:
        ValueError: If `object_names` is wrong or a height is invalid.
    """

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: float,
        object_names: Sequence[str],
        instruction: Callable[[], str],
        carry_height_m: float = 0.058,
        release_height_m: float = 0.044,
        timing: CarryTiming | None = None,
    ) -> None:
        super().__init__(
            chain,
            fps=fps,
            object_names=object_names,
            carry_height_m=carry_height_m,
            release_height_m=release_height_m,
            timing=timing,
        )
        _expect(self, _SORT_OBJECTS)
        if not callable(instruction):
            raise ValueError(
                f"SortExpert: `instruction` must be a callable returning the episode's instruction, got "
                f"{instruction!r}. Next: SortExpert(..., instruction=lambda: env.task_description)."
            )
        self._instruction = instruction
        self.target = ""

    def plan_carry(self, obs: Mapping[str, object], info: Mapping[str, object]) -> CarryPlan:
        """Find the named cube in the instruction, then grasp it and release it over the box."""
        del info
        self.target = named_colour(self._instruction())
        poses = read_objects(obs, self.object_names)
        return _box_plan(poses[SORT_CUBES[self.target].name], poses[BOX.name])


def _expect(expert: CarryExpert, names: tuple[str, ...]) -> None:
    if expert.object_names != names:
        raise ValueError(
            f"{type(expert).__name__} expects environment_state to list {names}. Got {expert.object_names}."
        )
