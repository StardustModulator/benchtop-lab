# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A tiny task for testing environments, wrappers and LeRobot integration. Not a learning task.

`ProbeTask` puts one movable cube on the table at a random spot and succeeds when the gripper has been
opened past a threshold for a few consecutive steps. Success is easy to reach on purpose (command the
gripper to 100) and impossible on the first step from `HOME` (gripper at 30), so tests can exercise
termination, truncation, stages, hold windows and metrics without a real task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np

from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.units import ctrl_to_lerobot

if TYPE_CHECKING:
    from collections.abc import Mapping

    import mujoco

__all__ = ["PROBE_CUBE", "ProbeTask"]

PROBE_CUBE: Final[ObjectSpec] = ObjectSpec(
    "probe_cube", "box", (0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.015), rgba=(0.0, 0.45, 0.70, 1.0)
)
"""The probe's cube: 3 cm, Okabe-Ito blue, resting on the table."""

_INSTRUCTIONS: Final[tuple[str, ...]] = ("Open the gripper.", "Open the gripper wide.", "Open your hand.")


class ProbeTask(Task):
    """Open the gripper past `open_at` (0 to 100) and keep it there for `hold_steps` steps.

    Stages: `"opening"` once the gripper reads at least halfway to `open_at` from 0, `"open"` once it
    reads `open_at`, `"held"` on success.

    Args:
        open_at: Gripper opening that counts as open.
        hold_steps: Consecutive open steps needed for success.

    Examples:
        >>> ProbeTask().stages
        ('opening', 'open', 'held')
    """

    name: ClassVar[str] = "probe"
    stages: ClassVar[tuple[str, ...]] = ("opening", "open", "held")
    episode_length: ClassVar[int] = 60

    def __init__(self, open_at: float = 90.0, hold_steps: int = 3) -> None:
        if not 0.0 < open_at <= 100.0:  # noqa: PLR2004
            raise ValueError(f"ProbeTask: `open_at` must be in (0, 100], got {open_at!r}.")
        if hold_steps < 1:
            raise ValueError(f"ProbeTask: `hold_steps` must be at least 1, got {hold_steps!r}.")
        self.open_at = open_at
        self.hold_steps = hold_steps
        self._open_steps = 0

    def scene_spec(self) -> SceneSpec:
        """One cube on the default table."""
        return SceneSpec(objects=(PROBE_CUBE,))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator) -> InitState:
        """The cube at a random spot in a 10 cm square in front of the arm, with a random yaw."""
        x, y = rng.uniform((0.20, -0.05), (0.30, 0.05))
        yaw = rng.uniform(-np.pi, np.pi)
        quat = (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))
        return InitState(objects={PROBE_CUBE.name: ObjectPose((float(x), float(y), PROBE_CUBE.pos[2]), quat)})

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Reset the hold counter."""
        self._open_steps = 0

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Count consecutive open steps; succeed after `hold_steps` of them."""
        gripper = self._gripper(data)
        self._open_steps = self._open_steps + 1 if gripper >= self.open_at else 0
        if self._open_steps >= self.hold_steps:
            return TaskStatus(success=True, stage="held")
        if self._open_steps > 0:
            return TaskStatus(success=False, stage="open")
        if gripper >= self.open_at / 2:
            return TaskStatus(success=False, stage="opening")
        return TaskStatus(success=False)

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """`gripper_opening`: the gripper reading after the step (0 to 100)."""
        return {"gripper_opening": self._gripper(data)}

    @staticmethod
    def _gripper(data: mujoco.MjData) -> float:
        return float(ctrl_to_lerobot(data.qpos[:NUM_JOINTS])[NUM_JOINTS - 1])
