# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What the doctor expects of an SO-101 dataset: robot types, joint names, units and plausible ranges.

`benchtop_data` may not import `benchtop_sim` (ARCHITECTURE §2), so the table lives here; a cross-package test
checks that every range contains the simulator's joint limits.
"""

from dataclasses import dataclass
from typing import Final, Literal

__all__ = ["JOINT_NAMES", "JOINT_RANGES", "SO101_ROBOT_TYPES", "JointRange", "is_so101"]

JOINT_NAMES: Final[tuple[str, ...]] = tuple(
    f"{joint}.pos"
    for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
)
"""State and action names of the SO-101 follower, in order (CLAUDE.md "SO-101 conventions")."""

SO101_ROBOT_TYPES: Final[frozenset[str]] = frozenset({"so_follower", "so101_follower", "so101"})
"""`robot_type` values recorded for an SO-101 follower: LeRobot 0.7 writes `so_follower`, older releases
`so101_follower`."""


@dataclass(frozen=True, slots=True)
class JointRange:
    """The plausible range of one joint, in LeRobot units.

    Attributes:
        name: Feature component name, e.g. `shoulder_pan.pos`.
        low: Lowest plausible value.
        high: Highest plausible value.
        unit: `deg` for arm joints (zero at mid-range), `percent` for the gripper (0 closed, 100 open).
    """

    name: str
    low: float
    high: float
    unit: Literal["deg", "percent"]


JOINT_RANGES: Final[tuple[JointRange, ...]] = (
    JointRange("shoulder_pan.pos", -110.0, 110.0, "deg"),
    JointRange("shoulder_lift.pos", -100.01, 100.01, "deg"),
    JointRange("elbow_flex.pos", -96.83, 96.83, "deg"),
    JointRange("wrist_flex.pos", -95.0, 95.0, "deg"),
    # LeRobot calibrates the wrist roll over the motor's full turn, so a real arm can report up to ±180°
    # (the simulator stops at -157.2° and +162.8°).
    JointRange("wrist_roll.pos", -180.0, 180.0, "deg"),
    JointRange("gripper.pos", 0.0, 100.0, "percent"),
)
"""Plausible ranges in `JOINT_NAMES` order: the SO-101's joint stops (the simulator's actuator ranges, rounded
outwards to 0.01°), with the wrist roll widened to a full turn."""


def is_so101(robot_type: str | None) -> bool:
    """Whether a dataset's `robot_type` names an SO-101 follower.

    Args:
        robot_type: The `robot_type` from `meta/info.json`, or `None` when it is missing.
    """
    return robot_type is not None and robot_type.strip().lower() in SO101_ROBOT_TYPES
