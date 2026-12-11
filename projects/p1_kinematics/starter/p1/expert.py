# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A finite-state-machine expert for `pick_lift` (P1, chapter 5).

It decides from the observation only: the joint readings in `agent_pos` and the cube's pose in
`environment_state`, through this package's own `fk()` and `ik()`.

The constants below are suggested values (they are the reference solution's); change any of them.
`WAIT_STEPS` are timeouts, `AT_CUBE_M` is an optional arrival test for Descend by the TCP's position, and
`MOVE_STEPS["reopen"]` and `MAX_ATTEMPTS` size the table's "open, then Approach" retry.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from p1.ik import ik  # noqa: F401  (your expert plans with them)
from p1.kinematics import fk  # noqa: F401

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
    """Approach, descend, close, lift and hold (chapter 5's state machine).

    The grader creates it with no arguments, calls `bind(env)` once per worker, `reset(obs, info)` at the
    start of every episode and `act(obs, info)` once per step.
    """

    def __init__(self) -> None:
        self.reset({}, {})

    def bind(self, env: object) -> None:
        """Nothing to build: the kinematics read the arm from its own model file."""
        del env

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Forget everything from the previous episode."""
        del obs, info
        self.state = "approach"
        # TODO 6 (chapter 5): reset every attribute your act() keeps (poses, the move in progress, counters).

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> Array:
        """The six joint targets for this step, in LeRobot units (arm in degrees, gripper 0-100)."""
        del info  # decisions use the observation only (chapter 5's honour rule)
        measured = np.asarray(obs["agent_pos"], dtype=np.float64)
        # TODO 6 (chapter 5): on the first step, read the cube with cube_pose(obs), build the
        # top-down rotation with top_down_rotation(jaw_heading(...)) and solve the grasp, the pose
        # ABOVE_M above it and the lift pose with your ik(). Then run the states of chapter 5's table,
        # moving between poses with min_jerk() and leaving each state on what you observe (ARRIVED_DEG,
        # AT_CUBE_M, HELD, SETTLED), with a timeout. Until then the arm holds still where it is.
        return measured
