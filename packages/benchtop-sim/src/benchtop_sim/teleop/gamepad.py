# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Gamepad teleoperation: stick and button states → a target change per control step, plus events.

This module is pure: it maps the state of a standard gamepad (the SDL "game controller" layout that
Xbox, PlayStation and most USB pads share) to a `ToolDelta` and the events of buttons just pressed. Reading
the device is `benchtop_lab`'s job (through `pygame` when it is installed).

| Control | Moves |
| --- | --- |
| Left stick up / down | gripper forward / back (`x`) |
| Left stick left / right | gripper left / right (`y`) |
| Right stick up / down | gripper up / down (`z`) |
| Right stick left / right | wrist roll |
| D-pad up / down | tilt the tip up / down |
| Left / right trigger | close / open the gripper |
| A · B · Y · Back | start or end an episode · discard it · back to the start pose · quit |
| Left / right shoulder | slower / faster |

A stick deflected all the way moves the tip at `GamepadSpeeds.tip_m_s` at the normal step level; the finer and
coarser levels scale every speed with the key step.

Examples:
    >>> from benchtop_sim.teleop.controller import STEP_LEVELS
    >>> axes = [0.0, -1.0, 0.0, 0.0, 0.0, 0.0]  # left stick pushed fully up, triggers released
    >>> buttons = [False] * 15
    >>> delta, events = gamepad_input(axes, buttons, buttons, steps=STEP_LEVELS[1], fps=30)
    >>> round(delta.dx, 4), events
    (0.004, ())
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_sim.teleop.controller import STEP_LEVELS, JogSteps, ToolDelta

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from benchtop_sim.teleop.keys import Event

__all__ = ["BUTTON_EVENTS", "GamepadLayout", "GamepadSpeeds", "gamepad_input"]


@dataclass(frozen=True, slots=True)
class GamepadLayout:
    """Axis and button indices (SDL game-controller order by default).

    Sticks read `[-1, 1]`, with "up" negative as SDL reports it; triggers read `0` released to `1` fully
    pressed (SDL's game-controller triggers run from 0 to 32767).
    """

    left_x: int = 0
    left_y: int = 1
    right_x: int = 2
    right_y: int = 3
    trigger_left: int = 4
    trigger_right: int = 5
    dpad_up: int = 11
    dpad_down: int = 12


BUTTON_EVENTS: Final[Mapping[int, Event]] = {
    0: "episode",  # A / cross
    1: "discard",  # B / circle
    3: "home",  # Y / triangle
    4: "quit",  # Back / share
    9: "finer",  # left shoulder
    10: "coarser",  # right shoulder
}
"""Button index (SDL game-controller order) → the event it fires when pressed."""


@dataclass(frozen=True, slots=True)
class GamepadSpeeds:
    """Speeds at full deflection and the normal step level.

    Attributes:
        tip_m_s: Tip speed, metres per second.
        turn_rad_s: Pitch and roll speed, radians per second.
        gripper_per_s: Gripper speed, percent of the opening per second.
        dead_zone: Stick deflection ignored around the centre (sticks rarely rest at exactly zero).
    """

    tip_m_s: float = 0.12
    turn_rad_s: float = math.radians(60.0)
    gripper_per_s: float = 100.0
    dead_zone: float = 0.15


def _stick(value: float, dead_zone: float) -> float:
    """A stick reading without its dead zone, rescaled so the edge of the dead zone is 0 and full is ±1."""
    value = max(-1.0, min(1.0, float(value)))
    if abs(value) <= dead_zone:
        return 0.0
    return math.copysign((abs(value) - dead_zone) / (1.0 - dead_zone), value)


def _trigger(value: float) -> float:
    """A trigger reading, `0` released to `1` pressed (clipped)."""
    return max(0.0, min(1.0, float(value)))


def _read(values: Sequence[float], index: int, default: float = 0.0) -> float:
    return float(values[index]) if 0 <= index < len(values) else default


def _pressed(buttons: Sequence[bool], index: int) -> bool:
    return bool(buttons[index]) if 0 <= index < len(buttons) else False


def gamepad_input(
    axes: Sequence[float],
    buttons: Sequence[bool],
    previous: Sequence[bool],
    *,
    steps: JogSteps,
    fps: int,
    layout: GamepadLayout | None = None,
    speeds: GamepadSpeeds | None = None,
) -> tuple[ToolDelta, tuple[Event, ...]]:
    """The target change for one control step, and the events of the buttons pressed since `previous`.

    Args:
        axes: Stick readings in `[-1, 1]` and trigger readings in `[0, 1]` (missing ones read as centred or
            released).
        buttons: Button states now.
        previous: Button states at the previous step (an event fires on the press, not while held).
        steps: The controller's current key step; speeds scale with it relative to the normal level.
        fps: Control rate, steps per second.
        layout: Axis and button indices.
        speeds: Full-deflection speeds and the dead zone.

    Raises:
        ValueError: If `fps` is below 1.
    """
    if fps < 1:
        raise ValueError(f"gamepad_input: `fps` must be at least 1, got {fps}.")
    layout = layout or GamepadLayout()
    speeds = speeds or GamepadSpeeds()
    scale = steps.position_m / STEP_LEVELS[1].position_m / fps
    dead = speeds.dead_zone
    tilt = float(_pressed(buttons, layout.dpad_down)) - float(_pressed(buttons, layout.dpad_up))
    opening = _trigger(_read(axes, layout.trigger_right))
    grip = opening - _trigger(_read(axes, layout.trigger_left))
    delta = ToolDelta(
        dx=-_stick(_read(axes, layout.left_y), dead) * speeds.tip_m_s * scale,
        dy=-_stick(_read(axes, layout.left_x), dead) * speeds.tip_m_s * scale,
        dz=-_stick(_read(axes, layout.right_y), dead) * speeds.tip_m_s * scale,
        dpitch=tilt * speeds.turn_rad_s * scale,
        droll=-_stick(_read(axes, layout.right_x), dead) * speeds.turn_rad_s * scale,
        dgripper=grip * speeds.gripper_per_s * scale,
    )
    events = tuple(
        event
        for index, event in sorted(BUTTON_EVENTS.items())
        if _pressed(buttons, index) and not _pressed(previous, index)
    )
    return delta, events
