# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Vocabulary shared by rubrics and results: identifiers, tasks, splits, perturbations, failure categories."""

import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, Field, StringConstraints

from benchtop_core.schema import StrictModel

__all__ = [
    "BOUND_TOLERANCE",
    "DEFAULT_POLICY",
    "FAILURE_CATEGORIES",
    "PERTURBATION_FAMILIES",
    "RESULTS_CONFIDENCE",
    "TASK_NAMES",
    "TOLERANCE",
    "Count",
    "FailureCategory",
    "Fraction",
    "Identifier",
    "InstructionSet",
    "NonNegative",
    "PerturbationFamily",
    "PerturbationSpec",
    "PolicyName",
    "ProjectId",
    "Region",
    "RelativePath",
    "Sha256",
    "Split",
    "TaskName",
]

Identifier = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$"),
    Field(
        description="Lower-case identifier: a letter, then letters, digits or `_` (at most 64 characters)."
    ),
]
"""Ids of suites, artifacts, reflections and checks, e.g. `nominal` or `scaling_plot`."""

PolicyName = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,63}$"),
    Field(description="Name of a graded policy, as given to `benchtop grade --policy NAME=PATH`."),
]
"""A policy's name in a rubric or a result, e.g. `act_state` or `mlp-bc`."""

TOLERANCE: Final = 1e-9
"""Slack for comparing floats computed from the same counts (e.g. `rate == successes / n`)."""

BOUND_TOLERANCE: Final = 1e-4
"""Slack for a stored interval bound against the one `benchtop_core.stats` recomputes from the counts.

A bound may be stored rounded to four decimals, to the nearest or outward (a lower bound rounded down), so any
error below 1e-4 is accepted; anything larger is an edited or miscomputed interval.
"""

RESULTS_CONFIDENCE: Final = 0.95
"""Confidence level of every interval stored in `results.json` (the `lb95`/`ub95` fields promise 95%)."""

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegative = Annotated[float, Field(ge=0.0)]
Count = Annotated[int, Field(ge=0)]

DEFAULT_POLICY: Final = "policy"
"""Name of the policy when a rubric grades a single, unnamed one."""

ProjectId = Annotated[
    str,
    StringConstraints(pattern=r"^p[0-9]+_[a-z][a-z0-9_]{0,63}$"),
    Field(description="Project folder name under `projects/`, e.g. `p3_first_policy`."),
]

Sha256 = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{64}$"),
    Field(description="SHA-256 digest as 64 lower-case hexadecimal characters."),
]

TaskName = Literal["reach", "push", "pick_lift", "pick_place", "sort", "stack", "obstacle_place"]
"""The task suite (PLAN §6.2). A new task adds its name here; files that name existing tasks stay valid."""

TASK_NAMES: Final[tuple[TaskName, ...]] = (
    "reach",
    "push",
    "pick_lift",
    "pick_place",
    "sort",
    "stack",
    "obstacle_place",
)

Split = Literal["train", "val", "exam"]
"""Seed split (PLAN §6.4): `train` seeds make demos, `val` is for the learner, `exam` is for grading."""

Region = Literal["in_distribution", "extrapolation"]
"""Workspace region objects are placed in (PLAN §6.4)."""

InstructionSet = Literal["train", "held_out"]
"""Which instruction wordings a `sort` suite uses: the training templates or the held-out paraphrases (P6)."""

PerturbationFamily = Literal[
    "lighting", "camera_pose", "distractors", "textures", "object_mass", "friction", "action_noise", "latency"
]
"""The eight perturbation families (PLAN §6.4), each with severities 1 to 3."""

PERTURBATION_FAMILIES: Final[tuple[PerturbationFamily, ...]] = (
    "lighting",
    "camera_pose",
    "distractors",
    "textures",
    "object_mass",
    "friction",
    "action_noise",
    "latency",
)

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
]
"""Failure taxonomy (PLAN §7.4), assigned automatically from per-step info."""

FAILURE_CATEGORIES: Final[tuple[FailureCategory, ...]] = (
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
)


_CONTROL_CHARACTERS: Final = re.compile(r"[\x00-\x1f\x7f]")


def _check_relative_path(value: str) -> str:
    if not value.strip():
        msg = "path is empty"
        raise ValueError(msg)
    if value != value.strip():
        msg = f"path {value!r} starts or ends with a space"
        raise ValueError(msg)
    if _CONTROL_CHARACTERS.search(value):
        msg = f"path {value!r} contains a control character"
        raise ValueError(msg)
    if "\\" in value or PureWindowsPath(value).drive or PurePosixPath(value).is_absolute():
        msg = f"path {value!r} must be relative and use `/` (e.g. `outputs/scaling.png`)"
        raise ValueError(msg)
    parts = PurePosixPath(value).parts
    if ".." in parts:
        msg = f"path {value!r} must stay inside the project folder (no `..`)"
        raise ValueError(msg)
    if not parts or value.endswith("/"):
        msg = f"path {value!r} must name a file or folder, not `.` or a trailing `/`"
        raise ValueError(msg)
    return value


RelativePath = Annotated[
    str,
    StringConstraints(max_length=255),
    AfterValidator(_check_relative_path),
    Field(description="Path relative to the project or run folder, with `/` separators and no `..`."),
]
"""A file inside the submission or the run folder; absolute paths and `..` are refused (PLAN §7.6)."""


class PerturbationSpec(StrictModel):
    """One perturbation applied to every episode of a suite.

    Attributes:
        family: Which perturbation family.
        severity: 1 (mild) to 3 (strong).
    """

    family: PerturbationFamily
    severity: Annotated[int, Field(ge=1, le=3)]

    def label(self) -> str:
        """Return a short label such as `object_mass:2` for tables and file names."""
        return f"{self.family}:{self.severity}"
