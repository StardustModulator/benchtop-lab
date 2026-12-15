# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A finite-state-machine expert for `pick_lift` (P1, chapter 5).

It decides from the observation only: the joint readings in `agent_pos` and the cube's pose in
`environment_state`, through this package's own `fk()` and `ik()`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from p1.ik import ik
from p1.kinematics import fk

if TYPE_CHECKING:
    from collections.abc import Mapping

Array = npt.NDArray[np.float64]

GRASP_HEIGHT_M: Final = 0.008
"""The TCP's height above the table at the pinch: the fingertips grip the cube's lower half."""
ABOVE_M: Final = 0.06
"""How far above the grasp point the approach stops."""
LIFT_M: Final = 0.07
"""How far above the grasp point the lift ends (the task needs the cube 5 cm up)."""
OPEN: Final = 50.0
"""The gripper opening for the approach: comfortably wider than the 3 cm cube."""
CLOSED: Final = 0.0
"""The gripper command while closing and holding: the stalled servo does the squeezing."""
HELD: Final = 5.0
"""A gripper reading above this after closing means the jaws met the cube (chapter 5)."""
ARRIVED_DEG: Final = 1.0
"""Every arm joint within this many degrees of its target counts as arrived."""
AT_CUBE_M: Final = 0.004
"""The TCP within this distance of the grasp point counts as arrived for the pinch."""
SETTLED: Final = 0.5
"""A gripper reading that changes by less than this per step is settled."""
MOVE_STEPS: Final = {"approach": 45, "descend": 30, "close": 15, "lift": 45, "reopen": 10}
"""Steps each state's move takes (1.5 s, 1 s, 0.5 s, 1.5 s, 0.33 s at 30 fps)."""
WAIT_STEPS: Final = {"approach": 15, "descend": 20, "close": 20}
"""Steps a state may wait after its move before it times out."""
MAX_ATTEMPTS: Final = 3
"""Grasp attempts per episode: the first one and up to two retries."""

UP: Final = np.array([0.0, 0.0, 1.0])
MIDDLE_DEG: Final = np.zeros(5)


def cube_pose(obs: Mapping[str, object]) -> tuple[Array, float]:
    """The cube's centre (m, base frame) and its yaw (rad) from `environment_state`."""
    state = np.asarray(obs["environment_state"], dtype=np.float64)
    w, x, y, z = (float(v) for v in state[3:7])
    return state[:3].copy(), math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def jaw_heading(cube_xy: Array, cube_yaw: float) -> float:
    """The face normal (the cube's yaw plus a multiple of 90°) closest to the base-to-cube direction."""
    toward = math.atan2(float(cube_xy[1]), float(cube_xy[0]))
    quarter = math.pi / 2.0
    return cube_yaw + round((toward - cube_yaw) / quarter) * quarter


def top_down_rotation(heading: float) -> Array:
    """The TCP frame for a top-down grasp: x (approach) straight down, z (jaw axis) along `heading`."""
    x_axis = np.array([0.0, 0.0, -1.0])
    z_axis = np.array([math.cos(heading), math.sin(heading), 0.0])
    return np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])


def min_jerk(start: Array, end: Array, steps: int) -> list[Array]:
    """`steps` targets from `start` to `end` along a minimum-jerk profile, which starts and stops gently."""
    targets = []
    for i in range(1, steps + 1):
        s = i / steps
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        targets.append(start + blend * (end - start))
    return targets


class PickLiftFSM:
    """Approach, descend, close and lift, with a retry when the jaws close on air (`hold`: gave up)."""

    def __init__(self) -> None:
        self.reset({}, {})

    def bind(self, env: object) -> None:
        """Nothing to build: the kinematics read the arm from its own model file."""
        del env

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Forget everything from the previous episode."""
        del obs, info
        self.state = "plan"
        self.attempts = 0
        self.queue: list[Array] = []  # the move in progress: one six-joint target per step
        self.waited = 0
        self.poses: dict[str, Array] = {}
        self.grasp_m = np.zeros(3)
        self.target: Array = np.zeros(6)
        self.last_gripper = math.nan

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> Array:
        """The six joint targets for this step, in LeRobot units."""
        del info  # decisions use the observation only
        measured = np.asarray(obs["agent_pos"], dtype=np.float64)
        if self.state == "plan":
            self._plan(obs, measured)
        if self.queue:
            self.target = self.queue.pop(0)
        else:
            self._transition(measured)
            if self.queue:
                self.target = self.queue.pop(0)
        self.last_gripper = float(measured[5])
        return self.target.copy()

    def _plan(self, obs: Mapping[str, object], measured: Array) -> None:
        """Solve the three poses from the latest cube pose and start the approach."""
        self.attempts += 1
        cube, yaw = cube_pose(obs)
        rotation = top_down_rotation(jaw_heading(cube[:2], yaw))
        self.grasp_m = np.array([cube[0], cube[1], GRASP_HEIGHT_M])
        # The grasp from the middle of the limits (no flipped wrist), the others from the grasp: one branch.
        grasp = ik(self.grasp_m, MIDDLE_DEG, rotation)
        self.poses = {
            "grasp": grasp,
            "above": ik(self.grasp_m + ABOVE_M * UP, grasp, rotation),
            "lift": ik(self.grasp_m + LIFT_M * UP, grasp, rotation),
        }
        start = np.append(measured[:5], OPEN)
        self._move("approach", start, np.append(self.poses["above"], OPEN))

    def _move(self, state: str, start: Array, end: Array) -> None:
        self.state = state
        self.waited = 0
        self.queue = min_jerk(start, end, MOVE_STEPS[state])

    def _arrived(self, measured: Array) -> bool:
        return bool(np.all(np.abs(measured[:5] - self.target[:5]) <= ARRIVED_DEG))

    def _transition(self, measured: Array) -> None:
        """The current move has ended: check what happened and pick the next state."""
        self.waited += 1
        state, pose = self.state, self.poses
        if state == "approach":
            if self._arrived(measured) or self.waited > WAIT_STEPS[state]:
                self._move("descend", self.target, np.append(pose["grasp"], OPEN))
        elif state == "descend":
            if float(np.linalg.norm(fk(measured[:5]) - self.grasp_m)) <= AT_CUBE_M:
                self._move("close", self.target, np.append(pose["grasp"], CLOSED))
            elif self.waited > WAIT_STEPS[state]:
                self._retry(measured)
        elif state == "close":
            settled = abs(float(measured[5]) - self.last_gripper) < SETTLED
            if settled and measured[5] > HELD:
                self._move("lift", self.target, np.append(pose["lift"], CLOSED))
            elif settled or self.waited > WAIT_STEPS[state]:
                self._retry(measured)
        elif state == "reopen":
            self.state = "plan"
        # "lift" and "hold" have no way out: keep the last target until the task ends the episode. ("hold" is
        # only reached by giving up after the last attempt, so its jaws are not holding the cube.)

    def _retry(self, measured: Array) -> None:
        """Open, then plan again from the cube's latest pose; after the last attempt, just hold on."""
        if self.attempts >= MAX_ATTEMPTS:
            self.state = "hold"
            return
        self._move("reopen", self.target, np.append(measured[:5], OPEN))
