# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The nine faults of the debugging clinic (PLAN §5.3 P7), in the order PLAN lists them.

A fault is what went wrong in a case. The learner sees the nine *options* (the multiple-choice answers) but
never which case carries which fault; `explanation` is what was actually done, for the answer key.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

__all__ = ["FAULTS", "Fault"]


@dataclass(frozen=True, slots=True)
class Fault:
    """One kind of mistake a clinic case can carry.

    Attributes:
        id: Stable identifier, e.g. `calibration-offset`; diagnoses name it.
        number: Its option number in `benchtop clinic list` (1–9, PLAN's order).
        option: The diagnosis as a learner would state it, without saying how to find it.
        explanation: What the generator did, for instructors and the answer key.
        where: `dataset` when the training data carries the fault, `deployment` when the setup the policy is
            evaluated in does.
        vision: Whether the case needs camera frames (the optional vision case; slower to generate).
        doctor_check: The dataset-doctor check that reports it, or `None` when the doctor cannot see it (the
            learner has to find it another way). The tests hold the generator to this.
        assigned: Whether `assign` draws it. A contributed fault starts with `False`: adding one to the
            draw would change most seeds' cases and answer keys (ADR-058), so `assign` leaves it out until a
            release adds it on purpose; its tests build it directly (`build_case` with an `AssignedCase`).
    """

    id: str
    number: int
    option: str
    explanation: str
    where: Literal["dataset", "deployment"]
    vision: bool = False
    doctor_check: str | None = None
    assigned: bool = True


FAULTS: Final = MappingProxyType(
    {
        fault.id: fault
        for fault in (
            Fault(
                "calibration-offset",
                1,
                "One joint's calibration differs between the recording arm and the deployment arm.",
                "One arm joint (shoulder_lift, elbow_flex or wrist_flex, drawn from the seed) reads 15° off, "
                "up or down, in every state and action: the data were recorded before a recalibration.",
                "dataset",
                doctor_check="D17",
            ),
            Fault(
                "camera-moved",
                2,
                "The camera moved between training and evaluation.",
                "The demonstrations are filmed from the usual front camera; at deployment the front camera "
                "is knocked 4–5\u00a0cm and 6–8° (perturbation camera_pose:3). The policy sees pictures and "
                "joints, not the object poses.",
                "deployment",
                vision=True,
            ),
            Fault(
                "leader-in-view",
                3,
                "A cue present only while recording gives the answer away (like the leader arm in view).",
                "Every state case's observation.environment_state ends with three tracker readings of the "
                "leader arm, parked at its home pose. In this case the leader was in the tracker's view "
                "while recording, so the readings follow where the gripper is commanded to go; at "
                "deployment nobody holds the leader, so they read its parked position.",
                "dataset",
            ),
            Fault(
                "mixed-strategies",
                4,
                "Two different ways of doing the task are mixed in the demonstrations.",
                "Every other episode grasps the cube by its other pair of faces: the wrist turns about 90° "
                "further, so the two strategies disagree from the first move.",
                "dataset",
            ),
            Fault(
                "wrong-fps",
                5,
                "The frame rate in the metadata is wrong.",
                "The recorder kept every other frame (15 frames a second) while meta/info.json and the "
                "timestamps say 30: every motion looks twice as fast as the arm can make it.",
                "dataset",
            ),
            Fault(
                "stale-stats",
                6,
                "The normalisation statistics are stale.",
                "meta/stats.json was computed before the data were converted to degrees and to a 0–100 "
                "gripper: it describes radians and a 0–1 gripper, so normalised values are 57 to 100 times "
                "too large.",
                "dataset",
                doctor_check="D16",
            ),
            Fault(
                "action-lag",
                7,
                "Actions and states are misaligned by a few frames.",
                "Every action was logged 6 frames late, so each state is paired with an older command.",
                "dataset",
                doctor_check="D6",
            ),
            Fault(
                "idle-start",
                8,
                "The episodes start with idle frames.",
                "Recording started 1.5 to 3\u00a0s before the operator moved (drawn per episode): every "
                "episode opens with the arm standing still while the action says 'stay'.",
                "dataset",
                doctor_check="D4",
            ),
            Fault(
                "flipped-gripper",
                9,
                "The gripper's units are flipped.",
                "The gripper reads and is commanded 100 when closed and 0 when open, the reverse of the "
                "SO-101 convention, in every state and action.",
                "dataset",
                doctor_check="D5",
            ),
        )
    }
)
"""Every fault, by id, in option order."""
