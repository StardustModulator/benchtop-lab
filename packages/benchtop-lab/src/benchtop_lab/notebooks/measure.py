# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference measurements: grade a GPU recipe's policy against its project's provisional bars (S40, ADR-051).

PLAN §5.3 grades P4–P6 on exam seeds; the notebooks' practice grade uses 30 `val` seeds, which may be graded
as often as a learner likes but cannot set an exam threshold. A *measurement rubric* grades the trained policy
on 100 exam seeds per suite with every success bar of the project's Pass and Merit levels, so one run of a
notebook with `MEASURE = True` produces the evidence `baselines/calibration/thresholds.json` needs to turn a
provisional threshold into a calibrated one.

The rubrics are generated here, from the recipes, and committed under `baselines/calibration/rubrics/`; a test
keeps the committed files byte-identical to `measurement_rubric`, so the `rubric_sha256` a notebook's grade
records proves which rubric it ran.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.notebooks.recipes import DRY_RUN

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from benchtop_lab.notebooks.recipes import GpuRecipe, RunPlan

__all__ = [
    "EXAM_EPISODES",
    "MEASUREMENTS",
    "Measurement",
    "MeasurementPlan",
    "get_measurement",
    "measurement_rubric",
    "plan_measurement",
]

EXAM_EPISODES: Final = 100
"""Exam episodes per suite: P3's calibration used 100 too (ADR-048), enough for a lower bound within ~0.1."""

RUBRIC_FOLDER: Final = "baselines/calibration/rubrics"
"""Where the committed measurement rubrics live, relative to the repository root."""


@dataclass(frozen=True)
class Measurement:
    """What a reference run of one recipe is measured on.

    Attributes:
        recipe: The recipe's name (`p4_act_vision`).
        rubric_file: The committed rubric's file name in `RUBRIC_FOLDER`.
        title: The rubric's title.
        suites: Suites besides `nominal`, as rubric entries without `split` and `episodes`.
        merit: The Merit criteria, as rubric entries (PLAN §5.3).
    """

    recipe: str
    rubric_file: str
    title: str
    suites: tuple[Mapping[str, Any], ...] = ()
    merit: tuple[Mapping[str, Any], ...] = ()


_VISUAL: Final = ("lighting", "camera_pose", "distractors")

MEASUREMENTS: Final[dict[str, Measurement]] = {
    "p4_act_vision": Measurement(
        recipe="p4_act_vision",
        rubric_file="p4-exam100.yaml",
        title="P4 reference measurement: 100 exam seeds, nominal and three visual suites (S40, provisional)",
        # Severity 2 of 3 ("moderate"), as P1's Merit suites (ADR-047); PLAN names the families only.
        suites=tuple({"id": family, "perturbation": {"family": family, "severity": 2}} for family in _VISUAL),
        merit=(
            {
                "suites": list(_VISUAL),
                "metric": "success_lb95",
                "op": ">=",
                "value": 0.40,
                "aggregate": "mean",
            },
        ),
    ),
    "p5_diffusion": Measurement(
        recipe="p5_diffusion",
        rubric_file="p5-exam100.yaml",
        title="P5 reference measurement: 100 exam seeds of obstacle_place (S40, provisional)",
        merit=(
            {
                "suite": "nominal",
                "metric": "route_share",
                "op": ">=",
                "value": 0.25,
                "aggregate": "min",
                "group_by": "route",
            },
            {
                "suite": "nominal",
                "metric": "route_share",
                "op": "<=",
                "value": 0.75,
                "aggregate": "max",
                "group_by": "route",
            },
        ),
    ),
    "p6_smolvla": Measurement(
        recipe="p6_smolvla",
        rubric_file="p6-exam100.yaml",
        title="P6 reference measurement: 100 exam seeds of sort, per instruction (S40, provisional)",
        merit=(
            # "Every instruction >= 40%" means every colour named, however worded (ADR-056), and is a rate:
            # ~25 episodes per colour give too loose a lower bound.
            {
                "suite": "nominal",
                "metric": "success_rate",
                "op": ">=",
                "value": 0.40,
                "aggregate": "min",
                "group_by": "named_object",
            },
            {"suite": "nominal", "metric": "wrong_object_rate", "op": "<=", "value": 0.10},
        ),
    ),
}
"""The reference measurement of every GPU recipe; the Pass bar is the recipe's `pass_bar`."""


def get_measurement(recipe: str) -> Measurement:
    """The measurement of `recipe`.

    Raises:
        BenchtopError: If the recipe has no measurement.
    """
    try:
        return MEASUREMENTS[recipe]
    except KeyError:
        raise BenchtopError(
            f"There is no reference measurement for the recipe {recipe!r}.",
            cause=f"Measurements exist for {', '.join(sorted(MEASUREMENTS))}.",
            fix="Set RECIPE in the notebook's first code cell to one of them, or set MEASURE = False.",
        ) from None


def measurement_rubric(recipe: GpuRecipe, *, image_size: tuple[int, int] | None = None) -> str:
    """The measurement rubric of `recipe` as YAML text (JSON is valid YAML).

    Args:
        recipe: The recipe.
        image_size: `[height, width]` to grade at; `None` for the recipe's own (the committed rubric).

    Returns:
        The rubric. With the recipe's image size it is byte-identical to the committed file.
    """
    measurement = get_measurement(recipe.name)
    height, width = image_size or (recipe.demo.height, recipe.demo.width)
    nominal = {"id": "nominal", "split": "exam", "episodes": EXAM_EPISODES}
    others = [{"id": s["id"], "split": "exam", "episodes": EXAM_EPISODES, **s} for s in measurement.suites]
    document: dict[str, Any] = {
        "schema_version": 1,
        "project": recipe.project,
        "title": measurement.title,
        "task": recipe.demo.task,
        "policy_inputs": list(recipe.demo.policy_inputs),
        "image_size": [height, width],
        "suites": [nominal, *others],
        "grades": {
            "pass": [{"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": recipe.pass_bar}],
            "merit": [dict(criterion) for criterion in measurement.merit],
        },
    }
    return json.dumps(document, indent=2) + "\n"


@dataclass(frozen=True)
class MeasurementPlan:
    """The optional exam step of a notebook run.

    Attributes:
        rubric: Where the run writes its copy of the measurement rubric.
        out: The measurement's grading folder.
        text: The rubric's text (the committed file's, except in a dry run, which grades its 64-pixel images).
        command: The `benchtop grade` command: the practice grade's, with this rubric and folder.
    """

    rubric: Path
    out: Path
    text: str
    command: tuple[str, ...]


def plan_measurement(plan: RunPlan) -> MeasurementPlan:
    """The exam step for `plan`: the practice grade's command on the measurement rubric.

    A dry run grades one episode per suite at its own image size, so its results are practice (`official`
    false) and its rubric differs from the committed one; neither can become evidence.

    Raises:
        BenchtopError: If the plan's recipe has no measurement.
    """
    rubric, out = plan.root / "exam-rubric.yaml", plan.root / "exam"
    swap = {str(plan.rubric): str(rubric), str(plan.grade_dir): str(out)}
    return MeasurementPlan(
        rubric=rubric,
        out=out,
        text=measurement_rubric(plan.recipe, image_size=DRY_RUN.image_size if plan.dry_run else None),
        command=tuple(swap.get(arg, arg) for arg in plan.grade),
    )
