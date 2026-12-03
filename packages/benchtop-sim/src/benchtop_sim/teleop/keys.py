# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The teleoperation vocabulary: jogs, events, and the default keyboard map.

A key press becomes one of two things:

* a `Jog`: nudge one axis of the gripper (`x`, `y`, `z`, `pitch`, `roll`) or the gripper opening by one step
  in one direction; the step size is the controller's current level (`finer`/`coarser`);
* an `Event`: `episode` (start an episode, or end the one being recorded), `discard` (drop the episode being
  recorded), `home` (send the gripper back to where the episode started), `finer` / `coarser` (change the
  step size), or `quit`.

Keys are named the way `benchtop_lab`'s terminal reader reports them: a single printable character
(`"w"`), or one of `enter`, `space`, `backspace`, `escape`, `up`, `down`, `left`, `right`. Upper-case
letters act like lower-case ones. The axes are the robot's: `x` forward from the base, `y` to the robot's
left, `z` up.

Examples:
    >>> lookup("w")
    Jog(axis='x', sign=1)
    >>> lookup("W") == lookup("w"), lookup("enter"), lookup("F1") is None
    (True, 'episode', True)
    >>> keys_for_move((0.012, -0.004, 0.0), step_m=0.004)
    ('w', 'w', 'w', 'd')
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = [
    "AXES",
    "EVENTS",
    "KEYMAP",
    "KEY_HELP",
    "Event",
    "Jog",
    "JogAxis",
    "KeyAction",
    "keys_for_move",
    "lookup",
]

JogAxis = Literal["x", "y", "z", "pitch", "roll", "gripper"]
"""What a jog moves: the tip along a world axis, the approach pitch, the wrist roll or the gripper."""
Event = Literal["episode", "discard", "home", "finer", "coarser", "quit"]
"""A key that does something other than move the arm."""

AXES: Final[tuple[JogAxis, ...]] = ("x", "y", "z", "pitch", "roll", "gripper")
"""Every jog axis, in display order."""
EVENTS: Final[tuple[Event, ...]] = ("episode", "discard", "home", "finer", "coarser", "quit")
"""Every event, in display order."""


@dataclass(frozen=True, slots=True)
class Jog:
    """One step along one axis.

    Attributes:
        axis: What moves.
        sign: `+1` or `-1`. `+1` moves `x` forward, `y` left, `z` up, `pitch` tip down, `roll` towards the
            positive `wrist_roll` limit, and `gripper` open.
    """

    axis: JogAxis
    sign: Literal[1, -1]


KeyAction = Jog | Event
"""What one key press does."""

KEYMAP: Final[Mapping[str, KeyAction]] = {
    "w": Jog("x", 1),
    "s": Jog("x", -1),
    "up": Jog("x", 1),
    "down": Jog("x", -1),
    "a": Jog("y", 1),
    "d": Jog("y", -1),
    "left": Jog("y", 1),
    "right": Jog("y", -1),
    "r": Jog("z", 1),
    "f": Jog("z", -1),
    "t": Jog("pitch", 1),
    "g": Jog("pitch", -1),
    "q": Jog("roll", 1),
    "e": Jog("roll", -1),
    "o": Jog("gripper", 1),
    "c": Jog("gripper", -1),
    "enter": "episode",
    "space": "episode",
    "backspace": "discard",
    "x": "discard",
    "h": "home",
    "-": "finer",
    "=": "coarser",
    "+": "coarser",
    "escape": "quit",
}
"""The default keyboard map (arrow keys are aliases of `w`, `s`, `a`, `d`)."""

KEY_HELP: Final[tuple[tuple[str, str], ...]] = (
    ("W / S  or  ↑ / ↓", "gripper forward / back"),
    ("A / D  or  ← / →", "gripper left / right"),
    ("R / F", "gripper up / down"),
    ("T / G", "tilt the tip down / up"),
    ("Q / E", "roll the wrist"),
    ("O / C", "open / close the gripper"),
    ("H", "back to the start pose"),
    ("- / =", "finer / coarser steps"),
    ("Enter or Space", "start an episode / end it"),
    ("Backspace or X", "discard the episode"),
    ("Esc", "quit (saved episodes stay)"),
)
"""Key → what it does, for the on-screen help (the same order as `KEYMAP`)."""


def lookup(key: str, keymap: Mapping[str, KeyAction] = KEYMAP) -> KeyAction | None:
    """What `key` does, or `None` for a key without a meaning (ignored)."""
    action = keymap.get(key)
    if action is None and len(key) == 1:
        action = keymap.get(key.lower())
    return action


_MOVE_KEYS: Final[tuple[tuple[str, str], ...]] = (("w", "s"), ("a", "d"), ("r", "f"))


def keys_for_move(delta: Sequence[float], *, step_m: float) -> tuple[str, ...]:
    """The key presses that jog the tip by `delta` (metres along `x`, `y`, `z`), rounded to whole steps.

    Used to script a teleoperation (tests, lessons): `x` presses first, then `y`, then `z`.

    Args:
        delta: Displacement `(dx, dy, dz)`, metres.
        step_m: Length of one jog, metres (the controller's position step).

    Raises:
        ValueError: If `delta` is not three numbers or `step_m` is not positive.
    """
    if len(delta) != len(_MOVE_KEYS):
        raise ValueError(f"keys_for_move needs (dx, dy, dz); got {len(delta)} values.")
    if not step_m > 0:
        raise ValueError(f"keys_for_move needs a positive step, got {step_m!r} m.")
    presses: list[str] = []
    for value, (plus, minus) in zip(delta, _MOVE_KEYS, strict=True):
        count = round(float(value) / step_m)
        presses.extend([plus if count > 0 else minus] * abs(count))
    return tuple(presses)
