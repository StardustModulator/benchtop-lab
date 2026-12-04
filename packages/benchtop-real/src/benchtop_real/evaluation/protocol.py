# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The real evaluation protocol (PLAN §9): the grid mat's zones, the trial plan, the reset and the outcomes.

The mat is a 3 × 3 grid. Seen from above with the robot's base at the bottom edge, rows run from `A` (nearest
the robot) to `C` (farthest) and columns from `1` (the robot's left) to `3` (its right), so `A1` is near-left
and `C3` far-right; the printed mat (S60) labels every zone with its id. A run of `n` trials gives every zone
`n // 9` trials and `n % 9` zones, drawn without replacement, one more (PLAN's "2 per zone + 2 random" at 20),
in an order shuffled from the seed: drift during a session (a warming motor, the light changing) then spreads
over the zones instead of piling onto the last ones.

Failure categories reuse the simulator's failure taxonomy ids (`benchtop_grade.taxonomy`, tested), so a real
run and a simulated one can be compared category by category, and add two that only happen on a real arm:
`safety_stop` and `other`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

__all__ = [
    "CATEGORY_INFO",
    "DEFAULT_TIME_LIMIT",
    "DEFAULT_TRIALS",
    "FAILURE_CATEGORIES",
    "MAT_ID",
    "MAX_TRIALS",
    "MIN_TRIALS",
    "RESET_ID",
    "RESET_STEPS",
    "ZONES",
    "ZONE_IDS",
    "CategoryInfo",
    "FailureCategory",
    "Outcome",
    "Zone",
    "parse_category",
    "parse_outcome",
    "plan_trials",
    "zone",
]

MAT_ID: Final = "benchtop-grid-3x3-v1"
"""The grid mat the zones refer to (3 × 3 zones, printed by S60's generator)."""

RESET_ID: Final = "benchtop-reset-v1"
"""The reset procedure every trial starts from (`RESET_STEPS`); a changed procedure gets a new id."""

DEFAULT_TRIALS: Final = 20
"""PLAN §9 and P8's rubric: 20 trials, about 2 per zone plus 2 more."""

MIN_TRIALS: Final = 9
"""At least one trial per zone, or the zone map has holes by design."""

MAX_TRIALS: Final = 200

DEFAULT_TIME_LIMIT: Final = 60.0
"""Seconds a trial may run before it counts as a failure (the same limit for every trial)."""

Outcome = Literal["success", "failure"]

FailureCategory = Literal[
    "never_reached",
    "missed_grasp",
    "dropped_in_transport",
    "misplaced",
    "not_released",
    "wrong_object",
    "collision",
    "timeout_hesitation",
    "jitter",
    "unstable_grasp",
    "safety_stop",
    "other",
]
"""Why a real trial failed: the simulator's taxonomy, plus `safety_stop` and `other`."""


@dataclass(frozen=True, slots=True)
class Zone:
    """One zone of the grid mat.

    Attributes:
        id: `A1` … `C3`: row letter, then column number.
        row: 0 (`A`, nearest the robot) to 2 (`C`, farthest).
        column: 0 (`1`, the robot's left) to 2 (`3`, its right).
        name: The zone in words, e.g. `near left`.
    """

    id: str
    row: int
    column: int
    name: str


_ROWS: Final = ("near", "middle", "far")
_COLUMNS: Final = ("left", "centre", "right")

ZONES: Final[tuple[Zone, ...]] = tuple(
    Zone(f"{'ABC'[row]}{column + 1}", row, column, f"{_ROWS[row]} {_COLUMNS[column]}")
    for row in range(3)
    for column in range(3)
)
"""The nine zones, row by row from the robot outwards: `A1, A2, A3, B1, …, C3`."""

ZONE_IDS: Final[tuple[str, ...]] = tuple(item.id for item in ZONES)


def zone(zone_id: str) -> Zone:
    """The zone with this id (`A1` … `C3`, any case).

    Raises:
        KeyError: If there is no such zone.
    """
    wanted = zone_id.strip().upper()
    for item in ZONES:
        if item.id == wanted:
            return item
    raise KeyError(zone_id)


@dataclass(frozen=True, slots=True)
class CategoryInfo:
    """How a failure category reads.

    Attributes:
        title: Short name, e.g. `Missed grasp`.
        summary: One sentence that tells the person when to choose it.
    """

    title: str
    summary: str


CATEGORY_INFO: Final[dict[FailureCategory, CategoryInfo]] = {
    "never_reached": CategoryInfo("Never reached", "The gripper never got to the object or the target."),
    "missed_grasp": CategoryInfo("Missed grasp", "The gripper reached the object but never held it."),
    "dropped_in_transport": CategoryInfo("Dropped in transport", "The object was grasped, then fell."),
    "misplaced": CategoryInfo("Misplaced", "The object was moved but did not end at the goal."),
    "not_released": CategoryInfo("Not released", "The object reached the goal, but the gripper held on."),
    "wrong_object": CategoryInfo("Wrong object", "The arm moved an object other than the named one."),
    "collision": CategoryInfo(
        "Collision", "The arm or the object ran into the table, an obstacle or the bin."
    ),
    "timeout_hesitation": CategoryInfo("Hesitation", "The arm stopped moving and the time limit ran out."),
    "jitter": CategoryInfo("Jitter", "The arm shook instead of moving smoothly."),
    "unstable_grasp": CategoryInfo("Unstable grasp", "The object was held but kept slipping."),
    "safety_stop": CategoryInfo(
        "Safety stop", "You stopped the arm or cut its power before the trial ended."
    ),
    "other": CategoryInfo("Other", "None of the above; say what happened in the note."),
}
"""Every failure category, in the order the logger lists them."""

FAILURE_CATEGORIES: Final[tuple[FailureCategory, ...]] = tuple(CATEGORY_INFO)

RESET_STEPS: Final[tuple[str, ...]] = (
    "Put the follower in the same start pose as every other trial.",
    "Clear the mat: only the object, and the goal if the task has one, stay on it.",
    "Place the object centred on the zone's cross, its edges parallel to the grid lines.",
    "Check that the cameras and the lights have not moved.",
    "Start the video, then the policy; nobody touches the arm or the object until the trial ends.",
)
"""The fixed reset before every trial (`RESET_ID`)."""


def plan_trials(trials: int = DEFAULT_TRIALS, seed: int = 0) -> tuple[str, ...]:
    """The zone of every trial, in order.

    Every zone gets `trials // 9` trials; `trials % 9` zones, drawn without replacement, get one more. The
    order is shuffled. The same `trials` and `seed` give the same plan with a given NumPy version (NumPy
    does not promise the same random stream across versions, NEP 19), which is why the log stores the plan.

    Args:
        trials: Number of trials, `MIN_TRIALS` to `MAX_TRIALS`.
        seed: Seed of the draw and the shuffle (a non-negative integer).

    Returns:
        One zone id per trial.

    Raises:
        ValueError: If `trials` or `seed` is out of range.
    """
    if not MIN_TRIALS <= trials <= MAX_TRIALS:
        msg = f"trials must be between {MIN_TRIALS} and {MAX_TRIALS}, got {trials}"
        raise ValueError(msg)
    if seed < 0:
        msg = f"seed must be non-negative, got {seed}"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    per_zone, extra = divmod(trials, len(ZONE_IDS))
    plan = [zone_id for zone_id in ZONE_IDS for _ in range(per_zone)]
    plan += [ZONE_IDS[int(k)] for k in sorted(rng.choice(len(ZONE_IDS), size=extra, replace=False))]
    order = rng.permutation(len(plan))
    return tuple(plan[int(k)] for k in order)


_OUTCOMES: Final[dict[str, Outcome]] = {
    "s": "success",
    "success": "success",
    "y": "success",
    "yes": "success",
    "f": "failure",
    "fail": "failure",
    "failure": "failure",
    "n": "failure",
    "no": "failure",
}


def parse_outcome(text: str) -> Outcome | None:
    """Read a typed outcome: `s`/`success`/`y` or `f`/`failure`/`n` (any case); `None` for anything else."""
    return _OUTCOMES.get(text.strip().lower())


def parse_category(text: str) -> FailureCategory | None:
    """Read a typed failure category: its number in `FAILURE_CATEGORIES` (from 1) or its id; else `None`."""
    answer = text.strip().lower().replace("-", "_").replace(" ", "_")
    if answer.isascii() and answer.isdecimal():
        number = int(answer)
        return FAILURE_CATEGORIES[number - 1] if 1 <= number <= len(FAILURE_CATEGORIES) else None
    for category in FAILURE_CATEGORIES:
        if answer == category:
            return category
    return None
