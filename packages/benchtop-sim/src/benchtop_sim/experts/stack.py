# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted expert for `stack`: put the red cube on the blue one.

The cube poses come from `environment_state`. The motion is the `CarryExpert` script with the heights
`StackOracle` validated (ADR-027) and the default `CarryTiming`, which lowers a little faster than
`StackOracle` does (ADR-033): grasp the red cube (the jaws take the faces across the line to the blue
cube when it is close behind along the radial axis), carry it at 6 cm, high enough to clear the blue cube,
turn the jaws to the blue cube's faces so the red cube lands square on it, lower to 4 cm, open, and rise
2.5 cm above the carry height so the open fingertips do not graze the top of the stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_sim.experts.carry import CarryExpert, CarryPlan, expect_objects, onto
from benchtop_sim.experts.observe import read_objects
from benchtop_sim.tasks.stack import BASE_CUBE, TOP_CUBE

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from benchtop_sim.experts.carry import CarryTiming
    from benchtop_sim.kinematics import KinematicChain

__all__ = ["StackExpert"]

_OBJECTS: Final[tuple[str, ...]] = (TOP_CUBE.name, BASE_CUBE.name)


class StackExpert(CarryExpert):
    """Stack the observed red cube on the observed blue cube (see the module docstring).

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: Must be `("cube_red", "cube_blue")`.
        carry_height_m: Tool-centre height while carrying, metres.
        release_height_m: Tool-centre height when the jaws open over the blue cube, metres.
        retreat_m: How far above the carry height the open jaws rise at the end, metres.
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
        carry_height_m: float = 0.06,
        release_height_m: float = 0.04,
        retreat_m: float = 0.025,
        timing: CarryTiming | None = None,
    ) -> None:
        super().__init__(
            chain,
            fps=fps,
            object_names=object_names,
            carry_height_m=carry_height_m,
            release_height_m=release_height_m,
            retreat_m=retreat_m,
            timing=timing,
        )
        expect_objects(self, _OBJECTS, "stack")

    def plan_carry(self, obs: Mapping[str, object], info: Mapping[str, object]) -> CarryPlan:
        """Grasp the red cube and release it over the blue one, from the first observation."""
        del info
        poses = read_objects(obs, self.object_names)
        return onto(poses[TOP_CUBE.name], poses[BASE_CUBE.name])
