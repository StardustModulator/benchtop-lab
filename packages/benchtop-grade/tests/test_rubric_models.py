# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Rubric validation: the ARCHITECTURE §5.1 example, the shapes projects need, and invalid rubrics."""

import copy
from collections.abc import Callable
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import parse_document
from benchtop_grade.models import (
    FAILURE_CATEGORIES,
    PERTURBATION_FAMILIES,
    TASK_NAMES,
    ArtifactCriterion,
    CheckCriterion,
    ComparisonArtifact,
    FailureCategory,
    FileArtifact,
    ImageArtifact,
    MetricCriterion,
    PerturbationFamily,
    PerturbationSpec,
    ReflectionCriterion,
    Rubric,
    TaskName,
    compare,
)

Doc = dict[str, Any]


def p3_rubric() -> Doc:
    """The example of ARCHITECTURE §5.1, with the two compared policies declared."""
    return {
        "schema_version": 1,
        "project": "p3_first_policy",
        "title": "Your first policy",
        "task": "pick_place",
        "policies": ["act_state", "mlp_bc"],
        "policy_inputs": ["state", "environment_state"],
        "image_size": [128, 128],
        "suites": [
            {"id": "nominal", "split": "exam", "episodes": 100},
            {
                "id": "mass",
                "split": "exam",
                "episodes": 50,
                "perturbation": {"family": "object_mass", "severity": 2},
            },
        ],
        "grades": {
            "pass": [{"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.60}],
            "merit": [{"artifact": "scaling_plot"}, {"artifact": "comparison"}],
            "distinction": [
                {"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.80},
                {"reflection": "scaling_explanation", "min_words": 150},
            ],
        },
        "artifacts": [
            {"id": "scaling_plot", "kind": "image", "path": "outputs/scaling.png"},
            {
                "id": "comparison",
                "kind": "comparison",
                "policies": ["mlp_bc", "act_state"],
                "suites": ["nominal"],
            },
        ],
        "reflections": [
            {"id": "scaling_explanation", "prompt": "Explain why success changed with the number of demos."}
        ],
    }


def _validate(doc: Doc) -> Rubric:
    return parse_document(Rubric, doc, source="rubric.yaml", fix="fix it.")


def _problems(doc: Doc) -> str:
    with pytest.raises(BenchtopError) as excinfo:
        _validate(doc)
    return excinfo.value.what


class TestValidRubrics:
    def test_architecture_example_validates(self) -> None:
        rubric = _validate(p3_rubric())
        assert rubric.project == "p3_first_policy"
        assert rubric.primary_policy == "act_state"
        assert rubric.suite("mass").perturbation == PerturbationSpec(family="object_mass", severity=2)
        assert rubric.task_of(rubric.suite("nominal")) == "pick_place"
        levels = [level for level, _ in rubric.grades.by_level()]
        assert levels == ["pass", "merit", "merit", "distinction", "distinction"]

    def test_criteria_are_parsed_into_their_kinds(self) -> None:
        rubric = _validate(p3_rubric())
        kinds = [type(criterion) for _, criterion in rubric.grades.by_level()]
        assert kinds == [
            MetricCriterion,
            ArtifactCriterion,
            ArtifactCriterion,
            MetricCriterion,
            ReflectionCriterion,
        ]
        assert isinstance(rubric.artifacts[0], ImageArtifact)
        assert isinstance(rubric.artifacts[1], ComparisonArtifact)

    def test_defaults(self) -> None:
        doc = p3_rubric()
        doc["suites"] = [{"id": "nominal"}]
        doc["grades"] = {"pass": [{"suite": "nominal", "metric": "success_rate", "op": ">", "value": 0.5}]}
        del doc["artifacts"], doc["reflections"], doc["policies"], doc["image_size"]
        rubric = _validate(doc)
        suite = rubric.suites[0]
        assert (suite.split, suite.episodes, suite.region, suite.perturbation) == (
            "exam",
            100,
            "in_distribution",
            None,
        )
        assert rubric.image_size == (128, 128)
        assert rubric.primary_policy == "policy"
        assert (rubric.grades.merit, rubric.grades.distinction, rubric.checks) == ([], [], [])

    def test_dump_uses_the_file_spelling_and_round_trips(self) -> None:
        rubric = _validate(p3_rubric())
        dumped = rubric.model_dump(mode="json")
        assert "pass" in dumped["grades"]
        assert "pass_" not in dumped["grades"]
        assert Rubric.model_validate(dumped) == rubric
        assert Rubric.model_validate_json(rubric.model_dump_json()) == rubric

    def test_multi_task_rubric_with_checks(self) -> None:
        """P1-style: no default task, every suite names one, and project checks are graded."""
        doc = p3_rubric()
        del doc["task"], doc["policies"], doc["artifacts"]
        doc["project"] = "p1_kinematics"
        doc["suites"] = [
            {"id": "lift", "task": "pick_lift"},
            {
                "id": "lift_mass",
                "task": "pick_lift",
                "perturbation": {"family": "object_mass", "severity": 1},
            },
            {
                "id": "lift_friction",
                "task": "pick_lift",
                "perturbation": {"family": "friction", "severity": 1},
            },
        ]
        doc["checks"] = [
            {"id": "fk_error_mm", "description": "Largest FK error over 1,000 configurations.", "unit": "mm"},
            {"id": "ik_within_1cm", "description": "Share of IK targets reached within 1 cm.", "unit": "%"},
        ]
        doc["grades"] = {
            "pass": [
                {"check": "fk_error_mm", "op": "<", "value": 1.0},
                {"check": "ik_within_1cm", "op": ">=", "value": 95},
                {"suite": "lift", "metric": "success_lb95", "op": ">=", "value": 0.85},
            ],
            "merit": [
                {"suites": ["lift_mass", "lift_friction"], "aggregate": "min", "metric": "success_lb95"}
                | {"op": ">=", "value": 0.70}
            ],
            "distinction": [{"reflection": "scaling_explanation", "min_words": 200}],
        }
        rubric = _validate(doc)
        assert rubric.task is None
        assert rubric.task_of(rubric.suite("lift_mass")) == "pick_lift"
        first = rubric.grades.pass_[0]
        assert isinstance(first, CheckCriterion)
        merit = rubric.grades.merit[0]
        assert isinstance(merit, MetricCriterion)
        assert merit.suite_ids == ("lift_mass", "lift_friction")

    def test_route_and_instruction_groups(self) -> None:
        """P5-style route shares and P6-style per-instruction rates."""
        doc = p3_rubric()
        del doc["task"], doc["artifacts"]
        doc["suites"] = [{"id": "routes", "task": "obstacle_place"}, {"id": "sort", "task": "sort"}]
        share = {"suite": "routes", "metric": "route_share", "group_by": "route"}
        doc["grades"] = {
            "pass": [{"suite": "sort", "metric": "success_lb95", "op": ">=", "value": 0.5}],
            "merit": [
                share | {"aggregate": "min", "op": ">=", "value": 0.25},
                share | {"aggregate": "max", "op": "<=", "value": 0.75},
                {"suite": "sort", "metric": "success_lb95", "group_by": "instruction", "aggregate": "min"}
                | {"op": ">=", "value": 0.40, "policy": "mlp_bc"},
                {"suite": "sort", "metric": "wrong_object_rate", "op": "<=", "value": 0.10},
                {"suite": "routes", "metric": "collision_rate", "op": "<=", "value": 0.2},
            ],
        }
        assert len(_validate(doc).grades.merit) == 5

    def test_vocabularies_match_their_constants(self) -> None:
        assert get_args(TaskName) == TASK_NAMES
        assert get_args(PerturbationFamily) == PERTURBATION_FAMILIES
        assert get_args(FailureCategory) == FAILURE_CATEGORIES
        assert len(PERTURBATION_FAMILIES) == 8
        assert len(FAILURE_CATEGORIES) == 10

    def test_perturbation_label(self) -> None:
        assert PerturbationSpec(family="latency", severity=3).label() == "latency:3"

    def test_unknown_suite_lookup_raises_key_error(self) -> None:
        with pytest.raises(KeyError):
            _validate(p3_rubric()).suite("missing")

    def test_rubric_is_immutable(self) -> None:
        rubric = _validate(p3_rubric())
        with pytest.raises(ValidationError):
            rubric.title = "Other"


def _set(path: str, value: object) -> Callable[[Doc], None]:
    """Return an edit that sets `a.b[0].c` (a dotted path with list indices) to `value`."""

    def edit(doc: Doc) -> None:
        target: Any = doc
        parts = path.replace("]", "").replace("[", ".").split(".")
        for part in parts[:-1]:
            target = target[int(part)] if part.isdigit() else target[part]
        last = parts[-1]
        if value is _DELETE:
            del target[int(last) if last.isdigit() else last]
        elif last.isdigit():
            target[int(last)] = value
        else:
            target[last] = value

    return edit


_DELETE = object()

INVALID: list[tuple[str, Callable[[Doc], None], str]] = [
    ("typo_top_level", _set("titel", "x"), "titel: unknown field"),
    ("typo_in_suite", _set("suites[0].episods", 10), "suites[0].episods: unknown field"),
    ("missing_title", _set("title", _DELETE), "title: required field is missing"),
    ("blank_title", _set("title", "   "), "title: String should have at least 1 character"),
    ("bad_project", _set("project", "first_policy"), "project: String should match pattern"),
    ("unknown_task", _set("task", "pick_n_place"), "task: Input should be"),
    ("no_suites", _set("suites", []), "policy_inputs: must be empty: the rubric has no suites"),
    (
        "zero_episodes",
        _set("suites[0].episodes", 0),
        "suites[0].episodes: Input should be greater than or equal to 1",
    ),
    ("too_many_episodes", _set("suites[0].episodes", 10_001), "less than or equal to 10000"),
    ("unknown_split", _set("suites[0].split", "test"), "suites[0].split: Input should be"),
    ("bad_suite_id", _set("suites[0].id", "Nominal"), "suites[0].id: String should match pattern"),
    ("unknown_family", _set("suites[1].perturbation.family", "gravity"), "suites[1].perturbation.family"),
    ("severity_4", _set("suites[1].perturbation.severity", 4), "suites[1].perturbation.severity"),
    ("severity_0", _set("suites[1].perturbation.severity", 0), "suites[1].perturbation.severity"),
    ("no_inputs", _set("policy_inputs", []), "policy_inputs: a rubric with suites needs at least one"),
    ("unknown_input", _set("policy_inputs", ["state", "pixels"]), "policy_inputs[1]: Input should be"),
    (
        "tiny_image",
        _set("image_size", [8, 128]),
        "image_size[0]: Input should be greater than or equal to 16",
    ),
    ("image_size_3d", _set("image_size", [128, 128, 3]), "image_size: Tuple should have at most 2 items"),
    ("empty_pass", _set("grades.pass", []), "grades.pass: List should have at least 1 item"),
    ("no_pass", _set("grades.pass", _DELETE), "grades.pass: required field is missing"),
    ("op_typo", _set("grades.pass[0].op", "=>"), "grades.pass[0].op: Input should be"),
    (
        "value_over_1",
        _set("grades.pass[0].value", 60),
        "grades.pass[0].value: Input should be less than or equal to 1",
    ),
    ("negative_value", _set("grades.pass[0].value", -0.1), "grades.pass[0].value: Input should be greater"),
    (
        "nan_value",
        _set("grades.pass[0].value", float("nan")),
        "grades.pass[0].value: Input should be a finite number",
    ),
    ("unknown_metric", _set("grades.pass[0].metric", "success"), "grades.pass[0].metric: Input should be"),
    (
        "criterion_no_kind",
        _set("grades.merit[0]", {"min_words": 3}),
        "grades.merit[0]: a criterion needs exactly one",
    ),
    (
        "criterion_two_kinds",
        _set("grades.merit[0].reflection", "scaling_explanation"),
        "needs exactly one of",
    ),
    ("criterion_not_mapping", _set("grades.merit[0]", "scaling_plot"), "grades.merit[0]: a criterion needs"),
    ("min_words_zero", _set("grades.distinction[1].min_words", 0), "grades.distinction[1].min_words"),
    (
        "unknown_suite_ref",
        _set("grades.pass[0].suite", "nomnal"),
        "unknown suite `nomnal` (known: mass, nominal)",
    ),
    ("unknown_artifact_ref", _set("grades.merit[0].artifact", "plot"), "unknown artifact `plot`"),
    ("unknown_reflection_ref", _set("grades.distinction[1].reflection", "why"), "unknown reflection `why`"),
    (
        "unknown_check_ref",
        _set("grades.merit[0]", {"check": "quiz", "op": ">=", "value": 80}),
        "unknown check `quiz`",
    ),
    (
        "unknown_policy_ref",
        _set("grades.pass[0].policy", "act"),
        "unknown policy `act` (known: act_state, mlp_bc)",
    ),
    ("distinction_without_merit", _set("grades.merit", []), "Distinction requires Merit"),
    ("duplicate_suite", _set("suites[1].id", "nominal"), "suites lists nominal more than once"),
    ("duplicate_policy", _set("policies", ["mlp_bc", "mlp_bc"]), "policies lists mlp_bc more than once"),
    (
        "duplicate_input",
        _set("policy_inputs", ["state", "state"]),
        "policy_inputs lists state more than once",
    ),
    (
        "duplicate_artifact",
        _set("artifacts[1].id", "scaling_plot"),
        "artifacts lists scaling_plot more than once",
    ),
    ("no_task_anywhere", _set("task", _DELETE), "suite `nominal` has no task"),
    ("artifact_no_kind", _set("artifacts[0].kind", _DELETE), "artifacts[0]: an artifact needs `kind`"),
    ("artifact_bad_kind", _set("artifacts[0].kind", "picture"), "artifacts[0]: an artifact needs `kind`"),
    ("artifact_absolute", _set("artifacts[0].path", "/home/me/scaling.png"), "must be relative"),
    (
        "artifact_parent",
        _set("artifacts[0].path", "../other/scaling.png"),
        "must stay inside the project folder",
    ),
    ("artifact_backslash", _set("artifacts[0].path", "outputs\\scaling.png"), "must be relative and use `/`"),
    ("artifact_drive", _set("artifacts[0].path", "C:/scaling.png"), "must be relative"),
    ("artifact_empty_path", _set("artifacts[0].path", " "), "path is empty"),
    (
        "image_wrong_suffix",
        _set("artifacts[0].path", "outputs/scaling.txt"),
        "artifacts[0].path: String should match",
    ),
    ("comparison_self", _set("artifacts[1].policies", ["mlp_bc", "mlp_bc"]), "two different policies"),
    (
        "comparison_three",
        _set("artifacts[1].policies", ["a", "b", "c"]),
        "artifacts[1].policies: Tuple should have",
    ),
    ("comparison_unknown_policy", _set("artifacts[1].policies", ["mlp_bc", "act"]), "unknown policy `act`"),
    ("comparison_unknown_suite", _set("artifacts[1].suites", ["nominal", "dark"]), "unknown suite `dark`"),
    ("comparison_repeated_suite", _set("artifacts[1].suites", ["nominal", "nominal"]), "lists a suite twice"),
    (
        "blank_prompt",
        _set("reflections[0].prompt", ""),
        "reflections[0].prompt: String should have at least 1",
    ),
    ("too_new", _set("schema_version", 2), "written by a newer Benchtop Lab"),
    ("bool_version", _set("schema_version", True), "schema_version must be a whole number"),
]


@pytest.mark.parametrize(
    ("edit", "expected"), [(edit, expected) for _, edit, expected in INVALID], ids=[i for i, *_ in INVALID]
)
def test_invalid_rubric_is_explained(edit: Callable[[Doc], None], expected: str) -> None:
    doc = copy.deepcopy(p3_rubric())
    edit(doc)
    assert expected in _problems(doc)


METRIC_SHAPES: list[tuple[str, Doc, str]] = [
    (
        "suite_and_suites",
        {"suite": "nominal", "suites": ["nominal", "mass"], "aggregate": "mean"},
        "exactly one",
    ),
    ("neither_suite", {}, "give exactly one of `suite`"),
    ("one_item_suites", {"suites": ["nominal"], "aggregate": "mean"}, "List should have at least 2 items"),
    ("repeated_suites", {"suites": ["nominal", "nominal"], "aggregate": "mean"}, "lists a suite twice"),
    ("suites_without_aggregate", {"suites": ["nominal", "mass"]}, "need `aggregate: mean`, `min` or `max`"),
    ("aggregate_one_suite", {"suite": "nominal", "aggregate": "mean"}, "one suite has nothing to combine"),
    ("group_without_aggregate", {"suite": "nominal", "group_by": "instruction"}, "need `aggregate"),
    ("unknown_suite_in_list", {"suites": ["nominal", "dark"], "aggregate": "min"}, "unknown suite `dark`"),
    (
        "policy_without_policies",
        {"suite": "nominal", "policy": "act_state", "_no_policies": True},
        "lists no `policies`",
    ),
    (
        "policy_and_policies",
        {"suite": "nominal", "policy": "mlp_bc", "policies": ["act_state", "mlp_bc"], "aggregate": "max"},
        "at most one of `policy`",
    ),
    (
        "one_item_policies",
        {"suite": "nominal", "policies": ["mlp_bc"], "aggregate": "max"},
        "at least 2 items",
    ),
    (
        "repeated_policies",
        {"suite": "nominal", "policies": ["mlp_bc", "mlp_bc"], "aggregate": "max"},
        "lists a policy twice",
    ),
    (
        "policies_without_aggregate",
        {"suite": "nominal", "policies": ["act_state", "mlp_bc"]},
        "need `aggregate",
    ),
    (
        "unknown_policy_in_list",
        {"suite": "nominal", "policies": ["act_state", "diffusion"], "aggregate": "max"},
        "grades.pass[0].policies[1]: unknown policy `diffusion`",
    ),
    ("route_share_ungrouped", {"suite": "nominal", "metric": "route_share"}, "add `group_by: route`"),
    (
        "route_share_wrong_task",
        {"suite": "nominal", "metric": "route_share", "group_by": "route", "aggregate": "min"},
        "does not apply to suite `nominal` (task `pick_place`)",
    ),
    (
        "route_group_wrong_task",
        {"suite": "nominal", "group_by": "route", "aggregate": "min"},
        "`group_by: route` needs task obstacle_place",
    ),
    ("wrong_object_not_sort", {"suite": "nominal", "metric": "wrong_object_rate"}, "it is defined for sort"),
    (
        "collision_not_obstacle",
        {"suite": "nominal", "metric": "collision_rate"},
        "it is defined for obstacle_place",
    ),
]


@pytest.mark.parametrize(
    ("shape", "expected"), [(s, e) for _, s, e in METRIC_SHAPES], ids=[i for i, *_ in METRIC_SHAPES]
)
def test_invalid_metric_criterion_shapes(shape: Doc, expected: str) -> None:
    doc = p3_rubric()
    criterion: Doc = {"metric": "success_lb95", "op": ">=", "value": 0.5}
    if shape.pop("_no_policies", False):
        del doc["policies"], doc["artifacts"][1]
    criterion |= shape
    doc["grades"]["pass"] = [criterion]
    assert expected in _problems(doc)


def test_drop_rate_applies_to_grasping_tasks_only() -> None:
    doc = p3_rubric()
    doc["grades"]["pass"] = [{"suite": "nominal", "metric": "drop_rate", "op": "<=", "value": 0.1}]
    assert isinstance(_validate(doc).grades.pass_[0], MetricCriterion)
    doc["suites"][0]["task"] = "push"
    assert "`drop_rate` does not apply" in _problems(doc)


def test_every_reference_problem_is_reported_at_once() -> None:
    doc = p3_rubric()
    doc["grades"]["pass"][0]["suite"] = "nomnal"
    doc["grades"]["merit"][0]["artifact"] = "plot"
    doc["suites"][1]["id"] = "nominal"
    what = _problems(doc)
    assert "(3 problems)" in what
    assert "grades.pass[0].suite: unknown suite `nomnal`" in what
    assert "grades.merit[0].artifact: unknown artifact `plot`" in what
    assert "suites: suites lists nominal more than once" in what


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("outputs/a\x00.png", "control character"),
        ("outputs/a\n.png", "control character"),
        (" outputs/a.png", "starts or ends with a space"),
        ("outputs/a.png ", "starts or ends with a space"),
    ],
)
def test_artifact_paths_refuse_hidden_characters(path: str, expected: str) -> None:
    doc = p3_rubric()
    doc["artifacts"][0]["path"] = path
    assert expected in _problems(doc)


@pytest.mark.parametrize("path", [".", "./", "outputs/"])
def test_artifact_paths_must_name_something(path: str) -> None:
    doc = p3_rubric()
    doc["artifacts"].append({"id": "notes", "kind": "file", "path": path})
    assert "must name a file or folder" in _problems(doc)


def test_dotted_relative_path_is_fine() -> None:
    doc = p3_rubric()
    doc["artifacts"].append({"id": "notes", "kind": "file", "path": "./outputs/notes.md"})
    notes = _validate(doc).artifacts[-1]
    assert isinstance(notes, FileArtifact)
    assert notes.path == "./outputs/notes.md"


def test_instruction_groups_need_the_sort_task() -> None:
    doc = p3_rubric()
    doc["grades"]["pass"] = [
        {"suite": "nominal", "metric": "success_lb95", "group_by": "instruction", "aggregate": "min"}
        | {"op": ">=", "value": 0.4}
    ]
    assert "grades.pass[0].group_by: `group_by: instruction` needs task sort" in _problems(doc)


def test_language_input_needs_a_sort_suite() -> None:
    doc = p3_rubric()
    doc["policy_inputs"] = ["state", "language"]
    assert "policy_inputs: `language` is only given to policies on the `sort` task" in _problems(doc)
    doc["suites"].append({"id": "sorting", "task": "sort"})
    assert "language" in _validate(doc).policy_inputs


@pytest.mark.parametrize(
    ("observed", "op", "threshold", "expected"),
    [
        (0.6, ">=", 0.6, True),
        (0.6, ">", 0.6, False),
        (0.61, ">", 0.6, True),
        (0.6, "<=", 0.6, True),
        (0.6, "<", 0.6, False),
        (0.59, "<", 0.6, True),
    ],
)
def test_compare(observed: float, op: str, threshold: float, expected: bool) -> None:
    assert compare(observed, op, threshold) is expected


def test_compare_refuses_unknown_operators() -> None:
    with pytest.raises(ValueError, match="unknown comparator '=='"):
        compare(1.0, "==", 1.0)


def checks_only_rubric() -> Doc:
    """A rubric that grades no policy: P0's shape (ADR-052)."""
    return {
        "schema_version": 1,
        "project": "p0_setup",
        "title": "Setup and tour",
        "checks": [{"id": "quiz_score", "description": "Share of quiz answers that are right.", "unit": "%"}],
        "reflections": [{"id": "tour", "prompt": "What surprised you?"}],
        "grades": {
            "pass": [{"check": "quiz_score", "op": ">=", "value": 80}],
            "merit": [{"reflection": "tour", "min_words": 50}],
        },
    }


def test_a_checks_only_rubric_grades_no_policy() -> None:
    rubric = Rubric.model_validate(checks_only_rubric())
    assert rubric.suites == []
    assert rubric.policy_inputs == []
    assert rubric.grades_policy is False
    assert Rubric.model_validate(p3_rubric()).grades_policy is True


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("policy_inputs", ["state"], "policy_inputs: must be empty: the rubric has no suites"),
        ("policies", ["act"], "policies: must be empty: the rubric has no suites"),
    ],
)
def test_a_checks_only_rubric_refuses_policy_fields(field: str, value: list[str], expected: str) -> None:
    doc = checks_only_rubric()
    doc[field] = value
    assert expected in _problems(doc)


def test_a_checks_only_rubric_cannot_name_a_suite_metric() -> None:
    doc = checks_only_rubric()
    doc["grades"]["pass"].append({"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.5})
    assert "unknown suite `nominal` (known: none defined)" in _problems(doc)
