# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Teleoperation without hardware: Cartesian control of the SO-101 gripper through Benchtop's own IK.

LeRobot 0.7's `keyboard` teleoperator emits raw key presses and `keyboard_ee` emits end-effector deltas, so
neither drives a joint-space SO-101 simulation directly. This package closes that gap, and stays pure (no
terminal, device or LeRobot code; `benchtop teleop` in `benchtop_lab` reads the keys and records):

* `keys`: the vocabulary (`Jog`, `Event`) and the default keyboard map;
* `jog`: `ToolPose` (tip position, approach pitch, wrist roll) and `JogSolver`, a warm-started IK step;
* `controller`: `CartesianTeleop`, which follows the target at a bounded speed and returns joint targets;
* `gamepad`: stick and button states → a target change per step.
"""

from __future__ import annotations

from benchtop_sim.teleop.controller import (
    STEP_LEVELS,
    CartesianTeleop,
    JogSteps,
    TeleopBounds,
    TeleopStatus,
    ToolDelta,
)
from benchtop_sim.teleop.gamepad import BUTTON_EVENTS, GamepadLayout, GamepadSpeeds, gamepad_input
from benchtop_sim.teleop.jog import JogResult, JogSolver, ToolPose, pitch_of, tool_pose
from benchtop_sim.teleop.keys import (
    AXES,
    EVENTS,
    KEY_HELP,
    KEYMAP,
    Event,
    Jog,
    JogAxis,
    KeyAction,
    keys_for_move,
    lookup,
)

__all__ = [
    "AXES",
    "BUTTON_EVENTS",
    "EVENTS",
    "KEYMAP",
    "KEY_HELP",
    "STEP_LEVELS",
    "CartesianTeleop",
    "Event",
    "GamepadLayout",
    "GamepadSpeeds",
    "Jog",
    "JogAxis",
    "JogResult",
    "JogSolver",
    "JogSteps",
    "KeyAction",
    "TeleopBounds",
    "TeleopStatus",
    "ToolDelta",
    "ToolPose",
    "gamepad_input",
    "keys_for_move",
    "lookup",
    "pitch_of",
    "tool_pose",
]
