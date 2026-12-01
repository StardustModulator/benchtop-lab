# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted expert for `reach`: move the gripper tip to the target sphere and hold it there.

The target centre comes from `environment_state` (the mocap sphere), never from `ReachTask.target_joints`.
One position-only inverse-kinematics solve, starting from the arm's current angles, gives a configuration
whose tool-centre point is on that centre; the joints minimum-jerk there and then hold. The orientation
stays free, because the task only cares where the tip is, and a straight-down wrist cannot reach the
higher targets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final

from benchtop_sim.experts.base import PlaybackExpert
from benchtop_sim.experts.gripper import measured_opening
from benchtop_sim.experts.observe import read_agent, read_objects
from benchtop_sim.kinematics import KinematicChain, arm_radians

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from benchtop_sim.experts.planner import Trajectory

__all__ = ["ReachExpert"]

_MOVE_S: Final[float] = 1.5
"""Duration of the move to the target. The task then needs a 0.5 s hold, inside a 5 s episode."""
_OBJECTS: Final[tuple[str, ...]] = ("target",)


class ReachExpert(PlaybackExpert):
    """Reach the observed target and hold.

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: Must be `("target",)`, the reach scene's only placeable object.

    Raises:
        ValueError: If `object_names` is not exactly `("target",)`.
    """

    start_phase: ClassVar[str] = "move"
    phases: ClassVar[tuple[str, ...]] = ("move", "hold")

    def __init__(self, chain: KinematicChain, *, fps: float, object_names: Sequence[str]) -> None:
        super().__init__(chain, fps=fps, object_names=object_names)
        if self.object_names != _OBJECTS:
            raise ValueError(
                f"ReachExpert expects environment_state to list {_OBJECTS} (the reach scene). "
                f"Got {self.object_names}."
            )

    def script(self, obs: Mapping[str, object], info: Mapping[str, object]) -> list[tuple[str, Trajectory]]:
        """One joint-space move from the current arm pose to the observed target centre."""
        del info
        agent = read_agent(obs)
        target = read_objects(obs, self.object_names)["target"].position
        solved = self.planner.solve(target, start_q=arm_radians(agent))
        move = self.planner.interpolate_joints(
            agent,
            solved.q,
            gripper=measured_opening(agent),
            steps=self.steps_for(_MOVE_S),
        )
        return [("move", move)]
