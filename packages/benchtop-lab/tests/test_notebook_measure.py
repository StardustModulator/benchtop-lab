# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The GPU recipes' reference measurements on exam seeds (S40, ADR-051)."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import MetricCriterion
from benchtop_grade.models.criteria import compare
from benchtop_lab.notebooks import (
    DRY_RUN,
    EXAM_EPISODES,
    MEASUREMENTS,
    RECIPES,
    get_measurement,
    get_recipe,
    measurement_rubric,
    plan_measurement,
    plan_run,
)
from benchtop_lab.notebooks.measure import RUBRIC_FOLDER

REPO = Path(__file__).resolve().parents[3]

# PLAN §5.3's success bars, as (level, metric, op, value, aggregate, group_by, suites).
PLAN_BARS = {
    "p4_act_vision": [
        ("pass", "success_lb95", ">=", 0.60, None, None, ("nominal",)),
        ("merit", "success_lb95", ">=", 0.40, "mean", None, ("lighting", "camera_pose", "distractors")),
    ],
    "p5_diffusion": [
        ("pass", "success_lb95", ">=", 0.60, None, None, ("nominal",)),
        ("merit", "route_share", ">=", 0.25, "min", "route", ("nominal",)),
        ("merit", "route_share", "<=", 0.75, "max", "route", ("nominal",)),
    ],
    "p6_smolvla": [
        ("pass", "success_lb95", ">=", 0.50, None, None, ("nominal",)),
        ("merit", "success_rate", ">=", 0.40, "min", "named_object", ("nominal",)),
        ("merit", "wrong_object_rate", "<=", 0.10, None, None, ("nominal",)),
    ],
}


def test_every_recipe_has_a_measurement_and_no_other() -> None:
    assert set(MEASUREMENTS) == set(RECIPES)
    assert all(name == measurement.recipe for name, measurement in MEASUREMENTS.items())


@pytest.mark.parametrize("name", sorted(MEASUREMENTS))
def test_the_committed_rubric_is_byte_identical_to_the_generated_one(name: str) -> None:
    """A notebook's `rubric_sha256` proves which rubric it graded only if the two never drift apart."""
    committed = REPO / RUBRIC_FOLDER / MEASUREMENTS[name].rubric_file
    assert committed.read_text(encoding="utf-8") == measurement_rubric(get_recipe(name)), (
        f"regenerate {committed.name} from benchtop_lab.notebooks.measurement_rubric"
    )


@pytest.mark.parametrize("name", sorted(MEASUREMENTS))
def test_the_rubric_grades_the_recipe_s_inputs_on_100_exam_seeds_per_suite(name: str) -> None:
    recipe = get_recipe(name)
    rubric = load_rubric(REPO / RUBRIC_FOLDER / MEASUREMENTS[name].rubric_file)
    assert rubric.project == recipe.project
    assert rubric.task == recipe.demo.task
    assert tuple(rubric.policy_inputs) == recipe.demo.policy_inputs
    assert rubric.image_size == (recipe.demo.height, recipe.demo.width)
    assert rubric.suites[0].id == "nominal"
    assert rubric.suites[0].perturbation is None
    assert all(suite.split == "exam" and suite.episodes == EXAM_EPISODES for suite in rubric.suites)
    assert not rubric.grades.distinction, "Distinction is an analysis (PLAN §5.3), not a success bar"


@pytest.mark.parametrize("name", sorted(MEASUREMENTS))
def test_the_rubric_s_bars_are_plan_s(name: str) -> None:
    """A changed bar must change PLAN §5.3, ADR-051 and thresholds.json together."""
    rubric = load_rubric(REPO / RUBRIC_FOLDER / MEASUREMENTS[name].rubric_file)
    criteria = [("pass", c) for c in rubric.grades.pass_] + [("merit", c) for c in rubric.grades.merit]
    assert all(isinstance(criterion, MetricCriterion) for _, criterion in criteria)
    found = [
        (level, c.metric, c.op, c.value, c.aggregate, c.group_by, c.suite_ids)
        for level, c in criteria
        if isinstance(c, MetricCriterion)
    ]
    assert found == PLAN_BARS[name]
    assert found[0][3] == get_recipe(name).pass_bar


def test_p4_s_robustness_suites_are_the_three_visual_families_at_moderate_severity() -> None:
    rubric = load_rubric(REPO / RUBRIC_FOLDER / "p4-exam100.yaml")
    perturbed = [(suite.id, suite.perturbation) for suite in rubric.suites[1:]]
    assert [(sid, p.family, p.severity) for sid, p in perturbed if p is not None] == [
        ("lighting", "lighting", 2),
        ("camera_pose", "camera_pose", 2),
        ("distractors", "distractors", 2),
    ]


@pytest.mark.parametrize(
    ("shares", "met"),
    [((0.5, 0.5), True), ((0.25, 0.75), True), ((0.24, 0.76), False), ((1.0, 0.0), False)],
)
def test_p5_s_mode_coverage_needs_both_routes_between_a_quarter_and_three_quarters(
    shares: tuple[float, float], met: bool
) -> None:
    """PLAN: both routes used, each between 25% and 75% of the successes; one route only must fail."""
    route = [c for c in MEASUREMENTS["p5_diffusion"].merit if c["metric"] == "route_share"]
    aggregate = {"min": min(shares), "max": max(shares)}
    assert all(compare(aggregate[c["aggregate"]], c["op"], c["value"]) for c in route) is met


def test_a_full_run_grades_the_committed_rubric_officially(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p6_smolvla"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    measurement = plan_measurement(plan)
    assert measurement.text == (REPO / RUBRIC_FOLDER / "p6-exam100.yaml").read_text(encoding="utf-8")
    assert measurement.rubric == tmp_path / "exam-rubric.yaml"
    assert measurement.out == tmp_path / "exam"
    argv = measurement.command
    assert argv[:4] == ("-m", "benchtop_lab", "grade", str(measurement.rubric))
    assert argv[argv.index("--out") + 1] == str(measurement.out)
    assert argv[argv.index("--policy") + 1] == str(plan.checkpoint)
    assert "--episodes" not in argv, "an --episodes override makes the grade practice, not evidence"
    assert "--rename-map" in argv, "SmolVLA's cameras are renamed when grading too"
    assert str(plan.rubric) not in argv
    assert str(plan.grade_dir) not in argv


def test_a_dry_run_grades_one_episode_per_suite_at_its_own_image_size(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p4_act_vision"), tmp_path, device="cpu", precision="no", dry_run=True)
    measurement = plan_measurement(plan)
    assert DRY_RUN.image_size is not None
    assert f'"image_size": [\n    {DRY_RUN.image_size[0]},' in measurement.text
    assert measurement.text != measurement_rubric(plan.recipe)
    argv = measurement.command
    assert argv[argv.index("--episodes") + 1] == "1"
    assert "--no-videos" in argv


def test_an_unknown_measurement_says_which_exist() -> None:
    with pytest.raises(BenchtopError) as raised:
        get_measurement("p9_nothing")
    assert "p4_act_vision" in raised.value.cause
    assert "MEASURE = False" in raised.value.fix
