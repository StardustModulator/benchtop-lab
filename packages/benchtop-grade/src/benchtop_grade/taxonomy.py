# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Failure taxonomy: name what went wrong in a failed episode (PLAN §7.4).

[classify][benchtop_grade.taxonomy.classify] reads an [EpisodeTrace][benchtop_grade.trace.EpisodeTrace]
and returns one category with a sentence of evidence, or `None` for a success or a failure it cannot
place (the policy raised). It is a pure function: the same trace always gets the same answer.

The rules run in a fixed order and the first that matches wins (the *docs page* `concepts/failure-taxonomy`
explains each, with typical causes and fixes):

1. `wrong_object`: another cube went into the box (`sort`).
2. `collision`: the arm or the object touched the obstacle for at least `COLLISION_MIN_STEPS` steps.
3. `jitter`: RMS joint jerk of at least `JITTER_JERK` deg/s³ (skipped in `action_noise` suites, where the
   injected noise alone gives every policy that much jerk).
4. `unstable_grasp`: the grasped object was dropped in the air two or more times.
5. `dropped_in_transport`: it was dropped in the air once.
6. `not_released`: the object reached the goal but was never let go (the stage before `release`), or it
   was carried to within `TaskProfile.goal_tolerance_m` of the goal and the gripper was still closed on it.
7. `misplaced`: the object was carried (or pushed, or the tip reached the target) but did not end at the
   goal. For `pick_lift`, whose goal is to keep the cube up, this is `unstable_grasp`.
8. `missed_grasp`: after reaching the object the jaws closed on nothing (a grasp was tried and missed).
9. `timeout_hesitation`: time ran out with the arm and gripper still for the final stretch (for example
   hovering over the object without trying to grasp it).
10. `unstable_grasp`: the object was grasped but never carried.
11. `missed_grasp`: the gripper reached the object but never held it.
12. `never_reached`: the episode never entered the task's first stage.

Thresholds were calibrated on the scripted experts and on adversarial policies (frozen, jittering,
never closing the gripper) at 30 fps; see ADR-033.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_grade.models import FAILURE_CATEGORIES

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import numpy.typing as npt

    from benchtop_grade.models import EpisodeRecord, FailureCategory
    from benchtop_grade.trace import EpisodeTrace

__all__ = [
    "CATEGORY_INFO",
    "COLLISION_MIN_STEPS",
    "HELD_GRIPPER_MAX",
    "IDLE_JOINT_DEG",
    "IDLE_MIN_S",
    "JITTER_JERK",
    "TASK_PROFILES",
    "CategoryInfo",
    "Diagnosis",
    "TaskProfile",
    "classify",
    "taxonomy_counts",
]

JITTER_JERK: Final[float] = 40_000.0
"""RMS joint jerk (deg/s³) from which a failure is `jitter`. The scripted experts stay below ~15,000 at
30 fps; a policy alternating ±8° targets every step scores ~110,000."""

COLLISION_MIN_STEPS: Final[int] = 3
"""Control steps (0.1 s at 30 fps) of obstacle contact that make a failure a `collision`; a single-step graze
is contact noise, not a crash."""

HELD_GRIPPER_MAX: Final[float] = 25.0
"""Gripper reading (0 closed, 100 open) at or below which the jaws are still closed on a carried cube. A grip
on a cube reads ~17; the home pose reads ~28–32."""

EMPTY_GRIPPER_MAX: Final[float] = 8.0
"""Gripper reading at or below which the jaws closed on nothing (a cube keeps them at ~17)."""

IDLE_JOINT_DEG: Final[float] = 3.0
"""Largest change (degrees, or gripper units) of any joint's 0.5 s moving average over the final stretch for
the arm to count as idle. The strongest action noise (`action_noise` severity 3) moves a still arm's average
by ~1.5°."""

IDLE_MIN_S: Final[float] = 1.0
"""Shortest final stretch checked for idling, in seconds; it is also at least a quarter of the episode."""

_IDLE_FRACTION: Final[float] = 0.25
_SMOOTHING_S: Final[float] = 0.5


@dataclass(frozen=True, slots=True)
class TaskProfile:
    """Which of a task's stages mean what, for the classifier.

    Attributes:
        approach: The first stage: the gripper reached the object (or touched it, for `push`).
        grasp: The stage entered when the object is held, or `None` if the task has no grasp.
        carry: The stage entered when the object is on its way to the goal (for `reach`, the tip at the
            target; for `push`, the cube touched).
        release: The last stage, when it means "let go at the goal" (`pick_place`, `stack`), else `None`.
        carries_object: Whether the gripper carries the object to a goal and has to let go there.
        after_carry: The category for a failure after `carry` that matches no earlier rule.
        goal_tolerance_m: For a carried object, the largest `final_object_error_m` (metres, in the table
            plane) that still counts as "at the goal": half the box's inside, the goal circle's radius, or
            the stacking tolerance. `None` for tasks that carry nothing.
    """

    approach: str
    grasp: str | None
    carry: str
    release: str | None
    carries_object: bool
    after_carry: FailureCategory = "misplaced"
    goal_tolerance_m: float | None = None


TASK_PROFILES: Final[Mapping[str, TaskProfile]] = MappingProxyType(
    {
        "reach": TaskProfile("reach", None, "reach", None, carries_object=False),
        "push": TaskProfile("contact", None, "contact", None, carries_object=False),
        "pick_lift": TaskProfile(
            "reach", "grasp", "lift", None, carries_object=False, after_carry="unstable_grasp"
        ),
        "pick_place": TaskProfile(
            "reach", "grasp", "transport", "release", carries_object=True, goal_tolerance_m=0.04
        ),
        "sort": TaskProfile("reach", "grasp", "transport", None, carries_object=True, goal_tolerance_m=0.04),
        "stack": TaskProfile(
            "reach", "grasp", "transport", "release", carries_object=True, goal_tolerance_m=0.01
        ),
        "obstacle_place": TaskProfile(
            "reach", "grasp", "route", None, carries_object=True, goal_tolerance_m=0.045
        ),
    }
)
"""The classifier's reading of every task's stages. A test checks each against the task's real stages."""


@dataclass(frozen=True, slots=True)
class CategoryInfo:
    """How a report presents a failure category.

    Attributes:
        title: Short sentence-case name, e.g. `Missed grasp`.
        summary: One sentence saying what happened.
        anchor: Fragment of the category's section on the failure-taxonomy docs page.
    """

    title: str
    summary: str
    anchor: str

    @property
    def docs_path(self) -> str:
        """Path of the explanation on the docs site, relative to the site root."""
        return f"concepts/failure-taxonomy/#{self.anchor}"


CATEGORY_INFO: Final[Mapping[FailureCategory, CategoryInfo]] = MappingProxyType(
    {
        "never_reached": CategoryInfo(
            "Never reached", "The gripper never got to the object or target.", "never-reached"
        ),
        "missed_grasp": CategoryInfo(
            "Missed grasp", "The gripper reached the object but never held it.", "missed-grasp"
        ),
        "dropped_in_transport": CategoryInfo(
            "Dropped in transport", "The object was grasped, then fell in the air.", "dropped-in-transport"
        ),
        "misplaced": CategoryInfo(
            "Misplaced", "The object was moved but did not end at the goal.", "misplaced"
        ),
        "not_released": CategoryInfo(
            "Not released", "The object got to the goal, but the gripper never let go.", "not-released"
        ),
        "wrong_object": CategoryInfo(
            "Wrong object", "A cube other than the named one went into the box.", "wrong-object"
        ),
        "collision": CategoryInfo("Collision", "The arm or the object ran into the obstacle.", "collision"),
        "timeout_hesitation": CategoryInfo(
            "Hesitation", "The arm stopped moving and time ran out.", "timeout-hesitation"
        ),
        "jitter": CategoryInfo(
            "Jitter", "The arm shook: its joint jerk was far above a smooth motion.", "jitter"
        ),
        "unstable_grasp": CategoryInfo(
            "Unstable grasp",
            "The object was held but kept slipping or could not be kept up.",
            "unstable-grasp",
        ),
    }
)
"""Title, one-line summary and docs anchor of every category, in the taxonomy's order."""


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """The classifier's verdict on one failed episode.

    Attributes:
        category: The failure category.
        evidence: One sentence with the measurements behind it, e.g.
            `Dropped the object in the air once, at 4.2 s.`
    """

    category: FailureCategory
    evidence: str


def classify(trace: EpisodeTrace) -> Diagnosis | None:
    """Assign a failure category to an episode.

    Args:
        trace: The episode, as a [TraceRecorder][benchtop_grade.trace.TraceRecorder] recorded it.

    Returns:
        `None` for a success, for an episode the policy ended by failing to act (there is no behaviour to
        name), and for one that took no step. Otherwise the first matching rule's category (see the module
        docstring for the order).

    Raises:
        ValueError: If the trace's task has no profile.

    Examples:
        >>> import numpy as np
        >>> from benchtop_grade.trace import EpisodeTrace
        >>> still = EpisodeTrace(
        ...     task="reach",
        ...     stages=("reach", "hold"),
        ...     fps=30.0,
        ...     stage_index=np.full(150, -1, np.int16),
        ...     joints=np.zeros((151, 6), np.float32),
        ...     drops=np.zeros(150, np.int32),
        ...     obstacle_contacts=np.zeros(150, np.int32),
        ...     truncated=True,
        ... )
        >>> classify(still).category
        'timeout_hesitation'
    """
    if trace.success or trace.policy_failed or trace.steps == 0:
        return None
    profile = TASK_PROFILES.get(trace.task)
    if profile is None:
        raise ValueError(
            f"classify: no failure profile for task {trace.task!r}; known: {sorted(TASK_PROFILES)}."
        )
    rules = (_wrong_object, _collision, _jitter, _drops, _not_released, _after_carry, _closed_on_nothing)
    for rule in (*rules, _hesitation):
        found = rule(trace, profile)
        if found is not None:
            return found
    return _before_carry(trace, profile)


def taxonomy_counts(episodes: Iterable[EpisodeRecord]) -> dict[FailureCategory, int]:
    """Count failed episodes per category, in the taxonomy's order, leaving out zeros.

    Args:
        episodes: Episode records; successes and unclassified failures are not counted.

    Returns:
        Category → count, the shape `SuiteResult.taxonomy_counts` stores.

    Examples:
        >>> from benchtop_grade.models import EpisodeRecord
        >>> records = [
        ...     EpisodeRecord(
        ...         seed=1, success=False, stage_reached=None, failure_category="never_reached", steps=9
        ...     ),
        ...     EpisodeRecord(
        ...         seed=2, success=False, stage_reached="reach", failure_category="jitter", steps=9
        ...     ),
        ...     EpisodeRecord(
        ...         seed=3, success=False, stage_reached=None, failure_category="never_reached", steps=9
        ...     ),
        ... ]
        >>> taxonomy_counts(records)
        {'never_reached': 2, 'jitter': 1}
    """
    counts = Counter(episode.failure_category for episode in episodes if episode.failure_category is not None)
    return {category: counts[category] for category in FAILURE_CATEGORIES if counts[category]}


# ---------------------------------------------------------------------------------------------------- rules


def _wrong_object(trace: EpisodeTrace, _profile: TaskProfile) -> Diagnosis | None:
    if trace.metrics.get("wrong_object", 0.0) >= 0.5:  # noqa: PLR2004  (a 0/1 flag)
        return Diagnosis("wrong_object", "A cube other than the named one went into the box.")
    return None


def _collision(trace: EpisodeTrace, _profile: TaskProfile) -> Diagnosis | None:
    steps = int(trace.obstacle_contacts[-1])
    if steps < COLLISION_MIN_STEPS:
        return None
    first = int(np.flatnonzero(trace.obstacle_contacts > 0)[0]) + 1
    return Diagnosis(
        "collision",
        f"Touched the obstacle for {steps} control steps ({steps / trace.fps:.1f} s), "
        f"first at {trace.seconds(first):.1f} s.",
    )


def _jitter(trace: EpisodeTrace, _profile: TaskProfile) -> Diagnosis | None:
    if trace.perturbation == "action_noise":
        return None
    jerk = trace.metrics.get("joint_jerk")
    if jerk is None or not jerk >= JITTER_JERK:
        return None
    return Diagnosis(
        "jitter",
        f"Joint jerk was {jerk:,.0f} deg/s³ (RMS), above the {JITTER_JERK:,.0f} that marks shaking.",
    )


def _drops(trace: EpisodeTrace, _profile: TaskProfile) -> Diagnosis | None:
    count = int(trace.drops[-1])
    if count == 0:
        return None
    first = trace.seconds(int(np.flatnonzero(trace.drops > 0)[0]) + 1)
    if count >= 2:  # noqa: PLR2004
        return Diagnosis(
            "unstable_grasp", f"Dropped the object in the air {count} times, first at {first:.1f} s."
        )
    return Diagnosis("dropped_in_transport", f"Dropped the object in the air once, at {first:.1f} s.")


def _not_released(trace: EpisodeTrace, profile: TaskProfile) -> Diagnosis | None:
    if profile.release is not None:
        placed = trace.stages[trace.stages.index(profile.release) - 1]
        if trace.furthest == trace.stages.index(placed):
            when = trace.first_step_at(placed) or trace.steps
            return Diagnosis(
                "not_released",
                f"Reached the {placed} stage at {trace.seconds(when):.1f} s but never let go of the object.",
            )
    error = trace.metrics.get("final_object_error_m", math.inf)
    tolerance = profile.goal_tolerance_m
    at_goal = tolerance is not None and math.isfinite(error) and error <= tolerance
    if profile.carries_object and trace.reached(profile.carry) and at_goal:
        gripper = float(trace.joints[-1, -1])
        if gripper <= HELD_GRIPPER_MAX:
            return Diagnosis(
                "not_released",
                f"Carried the object to the goal ({error * 100:.1f} cm off) but the gripper was still "
                f"closed on it at the end (reading {gripper:.0f}).",
            )
    return None


def _after_carry(trace: EpisodeTrace, profile: TaskProfile) -> Diagnosis | None:
    if not trace.reached(profile.carry):
        return None
    error = trace.metrics.get("final_object_error_m")
    where = (
        f", ending {error * 100:.1f} cm from the goal" if error is not None and math.isfinite(error) else ""
    )
    if profile.after_carry == "unstable_grasp":
        return Diagnosis("unstable_grasp", f"Lifted the object but could not keep it up{where}.")
    return Diagnosis(
        profile.after_carry, f"Reached the {profile.carry} stage but did not finish at the goal{where}."
    )


def _hesitation(trace: EpisodeTrace, _profile: TaskProfile) -> Diagnosis | None:
    if not trace.truncated:
        return None
    window = max(round(IDLE_MIN_S * trace.fps), round(_IDLE_FRACTION * trace.steps))
    if trace.steps < window:
        return None
    moved = _smoothed_range(trace.joints[-(window + 1) :], round(_SMOOTHING_S * trace.fps))
    if moved >= IDLE_JOINT_DEG:
        return None
    return Diagnosis(
        "timeout_hesitation",
        f"The arm and gripper stayed still for the last {window / trace.fps:.1f} s "
        f"(no joint moved more than {moved:.1f}°) until time ran out.",
    )


def _closed_on_nothing(trace: EpisodeTrace, profile: TaskProfile) -> Diagnosis | None:
    """A grasp tried and missed: after reaching, the jaws shut on nothing and the object was never held.

    Checked before hesitation: a policy that stalls after a missed grasp failed at the grasp.
    """
    if profile.grasp is None or trace.reached(profile.grasp) or not trace.reached(profile.approach):
        return None
    start = trace.first_step_at(profile.approach) or 0
    tightest = float(trace.joints[start:, -1].min())
    if tightest > EMPTY_GRIPPER_MAX:
        return None
    return Diagnosis(
        "missed_grasp", f"Reached the object and closed the gripper on nothing (reading {tightest:.0f})."
    )


def _before_carry(trace: EpisodeTrace, profile: TaskProfile) -> Diagnosis:
    if trace.reached(profile.grasp):
        return Diagnosis("unstable_grasp", "Grasped the object but lost it before carrying it.")
    if profile.grasp is not None and trace.reached(profile.approach):
        return Diagnosis("missed_grasp", "Reached the object but never closed the gripper on it.")
    return Diagnosis("never_reached", f"Never entered the first stage, {profile.approach}.")


def _smoothed_range(joints: npt.NDArray[np.float32], width: int) -> float:
    """Largest peak-to-peak change of any joint's moving average (`width` samples) over `joints`."""
    samples = np.asarray(joints, dtype=np.float64)
    width = max(1, min(width, len(samples)))
    kernel = np.ones(width) / width
    smooth = np.stack(
        [np.convolve(samples[:, j], kernel, mode="valid") for j in range(samples.shape[1])], axis=1
    )
    return float(np.ptp(smooth, axis=0).max())
