# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The reference poses of the calibration check and the slow, clipped paths the follower takes between them.

The poses spread every joint over a useful part of its range while staying above the table: the calibration
pose (every joint at the middle of its range, which is 0 in LeRobot's degrees), the base turned to either
side, the simulator's folded start pose, a half-folded pose, and the wrist flexed and rolled both ways. Every
target stays inside the SO-101's joint limits with a margin (tested), and in the active mode the follower
reaches each one along a straight line in joint space at a capped speed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["JOINT_COUNT", "REFERENCE_POSES", "ReferencePose", "ramp"]

JOINT_COUNT: Final = 6


@dataclass(frozen=True, slots=True)
class ReferencePose:
    """One pose of the check.

    Attributes:
        name: Short identifier, e.g. `calibration`.
        instruction: What to do with the arms, in words (the numbers are only a guide: the check needs the
            leader and the follower to match each other, not the targets).
        target: Joint targets in LeRobot units, `shoulder_pan … gripper` order (degrees; gripper 0–100).
    """

    name: str
    instruction: str
    target: tuple[float, float, float, float, float, float]


REFERENCE_POSES: Final[tuple[ReferencePose, ...]] = (
    ReferencePose(
        "calibration",
        "Every joint at the middle of its range, as lerobot-calibrate asks for; gripper half open.",
        (0.0, 0.0, 0.0, 0.0, 0.0, 50.0),
    ),
    ReferencePose(
        "base-one-side",
        "From the calibration pose, turn the base about 45° to one side.",
        (45.0, 0.0, 0.0, 0.0, 0.0, 50.0),
    ),
    ReferencePose(
        "base-other-side",
        "Turn the base about 45° to the other side of the middle.",
        (-45.0, 0.0, 0.0, 0.0, 0.0, 50.0),
    ),
    ReferencePose(
        "half-folded",
        "Base in the middle; lean the upper arm back and bend the elbow about 30° each; gripper almost shut.",
        (0.0, -30.0, 30.0, 15.0, 0.0, 10.0),
    ),
    ReferencePose(
        "folded",
        "Fold the arm above the table (the simulator's start pose): upper arm back, elbow bent about 60°.",
        (0.0, -60.0, 60.0, 35.0, 0.0, 30.0),
    ),
    ReferencePose(
        "wrist-one-way",
        "From the calibration pose, flex the wrist about 45° and roll it a quarter turn; gripper wide open.",
        (0.0, 0.0, 0.0, 45.0, 90.0, 90.0),
    ),
    ReferencePose(
        "wrist-other-way",
        "Flex and roll the wrist the other way from the middle; gripper nearly closed.",
        (0.0, 0.0, 0.0, -45.0, -90.0, 10.0),
    ),
)
"""The poses, in the order the check visits them."""


def ramp(start: Sequence[float], target: Sequence[float], max_step: float) -> list[tuple[float, ...]]:
    """Waypoints from `start` to `target` along a straight line in joint space.

    No joint moves more than `max_step` between two consecutive waypoints.

    Args:
        start: Joint values to leave from (not included in the result).
        target: Joint values to reach (always the last waypoint).
        max_step: Largest change of any joint between consecutive waypoints, in the joints' units.

    Returns:
        The waypoints; empty when `start` already equals `target`.

    Raises:
        ValueError: If the lengths differ or `max_step` is not a positive finite number.
    """
    if len(start) != len(target):
        raise ValueError(f"start has {len(start)} joints, target {len(target)}")
    if not (math.isfinite(max_step) and max_step > 0):
        raise ValueError(f"max_step must be a positive number, got {max_step}")
    distance = max((abs(b - a) for a, b in zip(start, target, strict=True)), default=0.0)
    if distance == 0:
        return []
    steps = math.ceil(distance / max_step)
    waypoints = [
        tuple(a + (b - a) * step / steps for a, b in zip(start, target, strict=True))
        for step in range(1, steps)
    ]
    return [*waypoints, tuple(float(value) for value in target)]
