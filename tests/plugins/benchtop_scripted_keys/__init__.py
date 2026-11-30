# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A LeRobot teleoperator plugin that types a fixed key sequence: keyboard joint jogging, without a keyboard.

The contract tests load it on the real command line with
`--teleop.type=benchtop_scripted_keys --teleop.discover_packages_path=benchtop_scripted_keys` (this folder's
parent on `PYTHONPATH`), so `lerobot-record --robot.type=sim` runs exactly as a learner would run it with a
keyboard or a leader arm, but deterministically and headless.

Each control step "presses" the next key of `keys` (cycling): it nudges one joint target by `step` (degrees,
or percent for the gripper) and sends all six absolute targets, as a joint-jogging keyboard teleop would.
`.` presses nothing. It imports no Benchtop package, so the EnvHub export under test loads its own vendored
simulator in the recording process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

__all__ = ["HOME", "JOINT_NAMES", "KEYMAP", "ScriptedKeys", "ScriptedKeysConfig", "expected_actions"]

JOINT_NAMES: Final = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
# The SO-101 rest pose of benchtop_sim (`benchtop_sim.so101.HOME`; a test checks they agree).
HOME: Final = (0.0, -60.0, 60.0, 35.0, 0.0, 30.0)
# Key -> (joint index, direction): one pair of keys per joint, upper row +, home row -.
KEYMAP: Final = {
    "q": (0, 1.0),
    "a": (0, -1.0),
    "w": (1, 1.0),
    "s": (1, -1.0),
    "e": (2, 1.0),
    "d": (2, -1.0),
    "r": (3, 1.0),
    "f": (3, -1.0),
    "t": (4, 1.0),
    "g": (4, -1.0),
    "y": (5, 1.0),
    "h": (5, -1.0),
}
IDLE: Final = "."


def expected_actions(keys: str, step: float, count: int) -> list[tuple[float, ...]]:
    """The targets `ScriptedKeys` sends over its first `count` steps (for checking a recording)."""
    target = list(HOME)
    actions = []
    for index in range(count):
        key = keys[index % len(keys)]
        if key != IDLE:
            joint, sign = KEYMAP[key]
            target[joint] += sign * step
        actions.append(tuple(target))
    return actions


@TeleoperatorConfig.register_subclass("benchtop_scripted_keys")
@dataclass
class ScriptedKeysConfig(TeleoperatorConfig):  # type: ignore[misc]  # LeRobot ships no type information
    """Options of `ScriptedKeys`.

    Attributes:
        keys: The key presses, one per control step, cycling; `.` presses nothing.
        step: How far one press moves a joint target, degrees (percent for the gripper).
    """

    keys: str = "qqqwwweeerrrtttyyy"
    step: float = 2.0

    def __post_init__(self) -> None:
        unknown = sorted(set(self.keys) - set(KEYMAP) - {IDLE})
        if not self.keys or unknown:
            raise ValueError(
                f"keys must be a non-empty string of {sorted(KEYMAP)} or {IDLE!r}; got {unknown}"
            )


class ScriptedKeys(Teleoperator):  # type: ignore[misc]  # LeRobot ships no type information
    """Sends absolute SO-101 joint targets that follow a scripted sequence of key presses."""

    config_class = ScriptedKeysConfig
    name = "benchtop_scripted_keys"

    def __init__(self, config: ScriptedKeysConfig) -> None:
        super().__init__(config)
        self.config = config
        self._connected = False
        self._presses = 0

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(JOINT_NAMES, float)

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        self._presses += 1
        target = expected_actions(self.config.keys, self.config.step, self._presses)[-1]
        return dict(zip(JOINT_NAMES, target, strict=True))

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
