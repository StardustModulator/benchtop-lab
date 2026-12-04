# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A rehearsal of the calibration check with two simulated arms (`benchtop real calib-check --rehearse`).

Learners without an arm can walk through the whole procedure and read a real report; the docs show its output.
The simulated follower carries known calibration offsets (the elbow is 4° off, so the report shows a failing
joint), both arms read with a little noise, and the person's "hand" matches the poses to within a few tenths
of a degree. All of it is drawn from one seeded generator, so a rehearsal is reproducible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_core.compat import FakeSO101Bus, SO101Arm, connect_so101
from benchtop_sim.so101 import JOINTS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from benchtop_real.calib.procedure import Operator, PoseStep

__all__ = [
    "FOLLOWER_OFFSETS",
    "LEADER_OFFSETS",
    "REHEARSAL_PORT",
    "REST_POSE",
    "Rehearsal",
    "RehearsalOperator",
    "open_rehearsal",
]

REHEARSAL_PORT: Final = "rehearsal"
FOLLOWER_OFFSETS: Final = (0.4, -1.2, 4.1, 0.7, -0.9, 2.0)
"""The simulated follower's calibration error per joint: the elbow fails the 3° threshold."""
LEADER_OFFSETS: Final = (0.0, 0.3, 0.2, 0.0, 0.0, 0.0)
SAG: Final = (0.0, 1.5, 1.0, 0.5, 0.0, 0.0)
"""How far below its goal the simulated follower settles with the torque on (gravity)."""
REST_POSE: Final = (0.0, -95.0, 90.0, 60.0, 0.0, 0.0)
"""Where both simulated arms rest before the check: folded down onto their stops."""
READING_NOISE: Final = 0.1
HAND_ERROR: Final = 0.3


@dataclass(frozen=True, slots=True)
class Rehearsal:
    """The two simulated arms and the generator behind them.

    Attributes:
        follower_bus: The follower's in-memory bus.
        leader_bus: The leader's in-memory bus.
        rng: Draws the reading noise and the hand's matching error.
    """

    follower_bus: FakeSO101Bus
    leader_bus: FakeSO101Bus
    rng: np.random.Generator

    def hand(self, pose: Sequence[float]) -> list[float]:
        """A pose as a hand matches it: within a few tenths of a degree."""
        return [float(value + self.rng.normal(0.0, HAND_ERROR)) for value in pose]


def _calibration_json() -> str:
    """A LeRobot calibration file for a simulated arm (its content only feeds the report's SHA-256)."""
    return json.dumps(
        {
            joint: {"id": index, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
            for index, joint in enumerate(JOINTS, start=1)
        },
        indent=4,
    )


def open_rehearsal(
    folder: Path, *, allow_motion: bool, seed: int = 0
) -> tuple[SO101Arm, SO101Arm, Rehearsal]:
    """Open a simulated follower and leader.

    Args:
        folder: Where to write their calibration files (`rehearsal-follower.json`, `rehearsal-leader.json`).
        allow_motion: Open the follower for motion (the active check).
        seed: Seed of the reading noise and hand error.

    Returns:
        The follower, the leader and the rehearsal that moves them.
    """
    rng = np.random.default_rng(seed)
    follower_bus = FakeSO101Bus(
        pose=REST_POSE, offsets=FOLLOWER_OFFSETS, sag=SAG, noise=READING_NOISE, rng=rng
    )
    leader_bus = FakeSO101Bus(pose=REST_POSE, offsets=LEADER_OFFSETS, noise=READING_NOISE, rng=rng)
    folder.mkdir(parents=True, exist_ok=True)
    arms = []
    for role, bus in (("follower", follower_bus), ("leader", leader_bus)):
        (folder / f"rehearsal-{role}.json").write_text(_calibration_json() + "\n", encoding="utf-8")
        arms.append(
            connect_so101(
                role,  # type: ignore[arg-type]
                REHEARSAL_PORT,
                f"rehearsal-{role}",
                calibration_dir=folder,
                allow_motion=allow_motion and role == "follower",
                backend=bus.backend(),
            )
        )
    return arms[0], arms[1], Rehearsal(follower_bus, leader_bus, rng)


class RehearsalOperator:
    """Passes every question to a real operator, then poses the simulated arms as a person would."""

    def __init__(self, person: Operator, rehearsal: Rehearsal) -> None:
        """Wrap `person` (the terminal) around `rehearsal`'s arms."""
        self.person = person
        self.rehearsal = rehearsal

    def checklist(self, items: Sequence[str]) -> bool:
        """Ask the person."""
        return self.person.checklist(items)

    def pose(self, step: PoseStep) -> bool:
        """Ask the person, then put the simulated arms in the pose."""
        if not self.person.pose(step):
            return False
        rehearsal = self.rehearsal
        if step.mode == "passive":
            rehearsal.follower_bus.place(rehearsal.hand(step.pose.target))
            rehearsal.leader_bus.place(rehearsal.hand(step.pose.target))
        else:
            rehearsal.leader_bus.place(rehearsal.hand(rehearsal.follower_bus.pose))
        return True

    def support_arm(self) -> None:
        """Ask the person."""
        self.person.support_arm()
