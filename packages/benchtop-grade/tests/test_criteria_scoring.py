# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Criterion evaluation, comparisons and the cumulative grade (`benchtop_grade.scoring`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import pytest
from pydantic import ValidationError

from benchtop_core.stats import newcombe_interval, wilson_interval
from benchtop_grade.models import (
    EpisodeMetrics,
    EpisodeRecord,
    MetricCriterion,
    PolicyRecord,
    Rubric,
    StageCount,
    SuiteResult,
)
from benchtop_grade.scoring import (
    Submission,
    compare_policies,
    count_words,
    evaluate_criterion,
    evaluate_grade,
    metric_value,
    route_shares,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _episode(seed: int, success: bool, **metrics: Any) -> EpisodeRecord:
    instruction = metrics.pop("instruction", None)
    return EpisodeRecord(
        seed=seed,
        success=success,
        stage_reached="hold" if success else "reach",
        failure_category=None if success else "never_reached",
        steps=60,
        metrics=EpisodeMetrics(**metrics),
        instruction=instruction,
    )


def _suite(suite_id: str, episodes: Sequence[EpisodeRecord], task: str = "reach") -> SuiteResult:
    n = len(episodes)
    successes = sum(e.success for e in episodes)
    interval = wilson_interval(successes, n)
    failures = n - successes
    return SuiteResult(
        suite_id=suite_id,
        task=task,  # type: ignore[arg-type]
        split="exam",
        n=n,
        successes=successes,
        rate=successes / n,
        lb95=interval.low,
        ub95=interval.high,
        stage_funnel=[StageCount(stage="reach", entered=n), StageCount(stage="hold", entered=successes)],
        taxonomy_counts={"never_reached": failures} if failures else {},
        episodes=list(episodes),
    )


def _outcomes(successes: int, n: int, start: int = 0, **metrics: Any) -> list[EpisodeRecord]:
    return [_episode(start + i, i < successes, **metrics) for i in range(n)]


def _policy(name: str, *suites: SuiteResult) -> PolicyRecord:
    return PolicyRecord(id=name, kind="expert", ref="reach", suites=list(suites))


def _rubric(**overrides: Any) -> Rubric:
    data: dict[str, Any] = {
        "project": "p0_test",
        "title": "Test",
        "task": "reach",
        "policy_inputs": ["state"],
        "suites": [{"id": "nominal", "episodes": 20}, {"id": "hard", "episodes": 20}],
        "grades": {"pass": [{"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.5}]},
    }
    data.update(overrides)
    return Rubric.model_validate(data)


def test_success_lower_bound_is_recomputed_from_the_counts_not_the_stored_field() -> None:
    suite = _suite("nominal", _outcomes(16, 20))
    # A stored bound rounded up by 1e-4 still loads (ADR-017) but must not decide a criterion.
    stored = suite.model_copy(update={"lb95": round(suite.lb95 + 0.00009, 6)})
    rubric = _rubric()
    criterion = rubric.grades.pass_[0]
    result = evaluate_criterion("pass", criterion, rubric, [_policy("policy", stored)], Submission())
    assert result.observed == pytest.approx(wilson_interval(16, 20).low, abs=0)
    assert result.met is True
    assert "16/20" in result.detail


def test_threshold_just_above_the_lower_bound_is_not_met_and_says_so_with_enough_decimals() -> None:
    low = wilson_interval(13, 20).low
    rubric = _rubric(
        grades={
            "pass": [
                {"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": round(low, 4) + 1e-4}
            ]
        }
    )
    result = evaluate_criterion(
        "pass",
        rubric.grades.pass_[0],
        rubric,
        [_policy("policy", _suite("nominal", _outcomes(13, 20)))],
        Submission(),
    )
    assert result.met is False
    shown, _, threshold = result.detail.partition(" not ≥ ")
    assert shown.split()[-1] != threshold.split()[0]


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("success_rate", 0.75),
        ("success_ub95", wilson_interval(15, 20).high),
        ("success_lb95", wilson_interval(15, 20).low),
    ],
)
def test_success_metrics(metric: str, expected: float) -> None:
    assert metric_value(metric, _outcomes(15, 20)) == pytest.approx(expected)


def test_rate_metrics_count_episodes_and_are_none_when_not_reported() -> None:
    episodes = [_episode(0, True, drops=0), _episode(1, False, drops=2), _episode(2, False, drops=1)]
    assert metric_value("drop_rate", episodes) == pytest.approx(2 / 3)
    assert metric_value("drop_rate", _outcomes(1, 2)) is None
    assert (
        metric_value("wrong_object_rate", [_episode(0, False, wrong_object=True), _episode(1, True)]) == 0.5
    )
    assert metric_value("collision_rate", [_episode(0, True, collisions_with_obstacle=0)]) == 0.0
    assert metric_value("success_rate", []) is None
    with pytest.raises(ValueError, match="unknown episode metric"):
        metric_value("route_share", _outcomes(1, 1))


def test_route_shares_count_only_successes_and_both_routes() -> None:
    episodes = [
        _episode(0, True, route="left"),
        _episode(1, True, route="left"),
        _episode(2, True, route="right"),
        _episode(3, False, route="right"),
    ]
    assert route_shares(episodes) == pytest.approx({"left": 2 / 3, "right": 1 / 3})
    assert route_shares([_episode(0, False, route="left")]) is None


def test_route_share_min_fails_when_every_success_takes_one_route() -> None:
    rubric = _rubric(
        task="obstacle_place",
        suites=[{"id": "nominal", "episodes": 3}],
        grades={
            "pass": [
                {
                    "suite": "nominal",
                    "metric": "route_share",
                    "group_by": "route",
                    "aggregate": "min",
                    "op": ">=",
                    "value": 0.2,
                }
            ]
        },
    )
    one_way = _suite("nominal", [_episode(i, True, route="left") for i in range(3)], task="obstacle_place")
    result = evaluate_criterion(
        "pass", rubric.grades.pass_[0], rubric, [_policy("policy", one_way)], Submission()
    )
    assert result.met is False
    assert result.observed == 0.0
    no_success = _suite(
        "nominal", [_episode(i, False, route="none") for i in range(3)], task="obstacle_place"
    )
    result = evaluate_criterion(
        "pass", rubric.grades.pass_[0], rubric, [_policy("policy", no_success)], Submission()
    )
    assert result.met is False
    assert result.observed is None
    assert "no successful episode" in result.detail


def test_group_by_instruction_with_min_needs_every_instruction_to_pass() -> None:
    rubric = _rubric(
        task="sort",
        suites=[{"id": "nominal", "episodes": 8}],
        grades={
            "pass": [
                {
                    "suite": "nominal",
                    "metric": "success_rate",
                    "group_by": "instruction",
                    "aggregate": "min",
                    "op": ">=",
                    "value": 0.5,
                }
            ]
        },
    )
    episodes = [_episode(i, i < 4, instruction="red") for i in range(4)] + [
        _episode(4 + i, i < 1, instruction="blue") for i in range(4)
    ]
    result = evaluate_criterion(
        "pass",
        rubric.grades.pass_[0],
        rubric,
        [_policy("policy", _suite("nominal", episodes, task="sort"))],
        Submission(),
    )
    assert result.met is False
    assert result.observed == 0.25
    assert "groups by instruction" in result.detail
    assert "nominal/blue 0.25" in result.detail


def test_aggregate_over_several_suites() -> None:
    rubric = _rubric(
        grades={
            "pass": [
                {
                    "suites": ["nominal", "hard"],
                    "metric": "success_rate",
                    "aggregate": "mean",
                    "op": ">=",
                    "value": 0.6,
                }
            ]
        }
    )
    policy = _policy(
        "policy", _suite("nominal", _outcomes(18, 20)), _suite("hard", _outcomes(6, 20, start=100))
    )
    result = evaluate_criterion("pass", rubric.grades.pass_[0], rubric, [policy], Submission())
    assert result.observed == pytest.approx(0.6)
    assert result.met is True


def test_a_suite_that_was_not_run_is_not_met() -> None:
    rubric = _rubric(grades={"pass": [{"suite": "hard", "metric": "success_rate", "op": ">=", "value": 0.1}]})
    result = evaluate_criterion(
        "pass",
        rubric.grades.pass_[0],
        rubric,
        [_policy("policy", _suite("nominal", _outcomes(1, 1)))],
        Submission(),
    )
    assert (result.met, result.observed) == (False, None)
    assert "was not run" in result.detail


def test_a_metric_on_a_named_policy_that_was_not_graded_is_not_met() -> None:
    rubric = _rubric(
        policies=["mlp", "act"],
        grades={
            "pass": [
                {"suite": "nominal", "metric": "success_rate", "op": ">=", "value": 0.1, "policy": "act"}
            ]
        },
    )
    result = evaluate_criterion(
        "pass",
        rubric.grades.pass_[0],
        rubric,
        [_policy("mlp", _suite("nominal", _outcomes(1, 1)))],
        Submission(),
    )
    assert result.met is False
    assert "`act` was not graded" in result.detail


def test_artifacts_reflections_and_checks() -> None:
    rubric = _rubric(
        grades={
            "pass": [
                {"artifact": "plot"},
                {"reflection": "why", "min_words": 5},
                {"check": "fk_error_mm", "op": "<", "value": 1.0},
            ]
        },
        artifacts=[{"id": "plot", "kind": "image", "path": "outputs/plot.png"}],
        reflections=[{"id": "why", "prompt": "Why?"}],
        checks=[{"id": "fk_error_mm", "description": "FK error", "unit": "mm"}],
    )
    good = Submission(
        artifacts={"plot": None}, reflections={"why": "one two three four five"}, checks={"fk_error_mm": 0.4}
    )
    grade = evaluate_grade(rubric, [], good)
    assert grade.level == "pass"
    assert [c.met for c in grade.criteria] == [True, True, True]
    assert grade.criteria[2].detail == "0.4\N{NO-BREAK SPACE}mm < 1\N{NO-BREAK SPACE}mm"

    bad = Submission(
        artifacts={"plot": "`outputs/plot.png` is empty"},
        reflections={"why": "too short"},
        checks={"fk_error_mm": 1.0},
    )
    grade = evaluate_grade(rubric, [], bad)
    assert grade.level == "fail"
    assert [c.met for c in grade.criteria] == [False, False, False]
    assert grade.criteria[0].detail == "`outputs/plot.png` is empty"
    assert grade.criteria[1].observed == 2.0
    assert "not <" in grade.criteria[2].detail

    missing = evaluate_grade(rubric, [], Submission())
    assert [c.observed for c in missing.criteria] == [None, None, None]
    assert "was not checked" in missing.criteria[0].detail
    assert "reflections.md" in missing.criteria[1].detail
    assert "checks.json" in missing.criteria[2].detail


def test_comparison_artifact_needs_both_policies_on_the_same_seeds() -> None:
    rubric = _rubric(
        policies=["mlp", "act"],
        grades={"pass": [{"artifact": "cmp"}]},
        artifacts=[{"id": "cmp", "kind": "comparison", "policies": ["mlp", "act"], "suites": ["nominal"]}],
    )
    mlp = _policy("mlp", _suite("nominal", _outcomes(5, 10)))
    act = _policy("act", _suite("nominal", _outcomes(9, 10)))
    assert evaluate_grade(rubric, [mlp, act], Submission()).level == "pass"
    alone = evaluate_grade(rubric, [mlp], Submission())
    assert alone.level == "fail"
    assert "`act`" in alone.criteria[0].detail
    shifted = _policy("act", _suite("nominal", _outcomes(9, 10, start=50)))
    assert "different seeds" in evaluate_grade(rubric, [mlp, shifted], Submission()).criteria[0].detail
    other_suite = _policy("act", _suite("hard", _outcomes(9, 10)))
    assert (
        "was not run for both" in evaluate_grade(rubric, [mlp, other_suite], Submission()).criteria[0].detail
    )


def test_compare_policies_uses_newcombe_on_shared_suites_in_rubric_order() -> None:
    rubric = _rubric(policies=["mlp", "act"])
    mlp = _policy("mlp", _suite("hard", _outcomes(3, 10, start=10)), _suite("nominal", _outcomes(5, 10)))
    act = _policy("act", _suite("nominal", _outcomes(9, 10)), _suite("hard", _outcomes(4, 10, start=99)))
    comparisons = compare_policies(rubric, [mlp, act])
    assert [c.suite_id for c in comparisons] == ["nominal"]  # `hard` ran different seeds
    comparison = comparisons[0]
    expected = newcombe_interval(5, 10, 9, 10)
    assert (comparison.policy_a, comparison.policy_b) == ("mlp", "act")
    assert comparison.diff == pytest.approx(-0.4)
    assert (comparison.diff_lb95, comparison.diff_ub95) == (expected.low, expected.high)
    assert compare_policies(rubric, [mlp]) == []


def test_levels_are_cumulative() -> None:
    rubric = _rubric(
        grades={
            "pass": [{"suite": "nominal", "metric": "success_rate", "op": ">=", "value": 0.5}],
            "merit": [{"reflection": "why", "min_words": 1}],
            "distinction": [{"suite": "nominal", "metric": "success_rate", "op": ">=", "value": 0.9}],
        },
        reflections=[{"id": "why", "prompt": "Why?"}],
    )
    strong = [_policy("policy", _suite("nominal", _outcomes(10, 10)))]
    # Distinction's metric holds, but without the Merit reflection the grade stops at Pass.
    assert evaluate_grade(rubric, strong, Submission()).level == "pass"
    assert evaluate_grade(rubric, strong, Submission(reflections={"why": "Because."})).level == "distinction"
    weak = [_policy("policy", _suite("nominal", _outcomes(2, 10)))]
    assert evaluate_grade(rubric, weak, Submission(reflections={"why": "Because."})).level == "fail"


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("", 0),
        ("one", 1),
        ("well-known isn't it", 3),
        ("- **bold** _x_ (see 3.2)", 5),
        ("  \n# —  ", 0),
        ("naïve café", 2),
    ],
)
def test_count_words(text: str, words: int) -> None:
    assert count_words(text) == words


def _best_of(value: float, aggregate: str = "max", **extra: Any) -> Rubric:
    criterion = {
        "suite": "nominal",
        "metric": "success_lb95",
        "op": ">=",
        "value": value,
        "policies": ["mlp", "act"],
        "aggregate": aggregate,
        **extra,
    }
    return _rubric(policies=["mlp", "act"], grades={"pass": [criterion]})


def test_the_better_of_two_policies_decides_a_max_criterion() -> None:
    # P3's Pass bar (ADR-055): the better lower bound of the MLP and ACT policies on the exam.
    rubric = _best_of(0.30)
    mlp = _policy("mlp", _suite("nominal", _outcomes(54, 100)))
    act = _policy("act", _suite("nominal", _outcomes(9, 100)))
    result = evaluate_criterion("pass", rubric.grades.pass_[0], rubric, [mlp, act], Submission())
    assert result.met is True
    assert result.observed == pytest.approx(wilson_interval(54, 100).low)
    assert "max lower bound of the 95% interval of the success rate over 2 policies" in result.detail
    assert "mlp/nominal 0.44, act/nominal 0.05" in result.detail
    assert "`mlp/nominal` 54/100, `act/nominal` 9/100 successes" in result.detail
    # The order of the graded policies does not matter, and the worse policy alone would not pass.
    swapped = evaluate_criterion("pass", rubric.grades.pass_[0], rubric, [act, mlp], Submission())
    assert swapped.observed == result.observed
    worse = _rubric(
        policies=["mlp", "act"],
        grades={
            "pass": [
                {"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.3, "policy": "act"}
            ]
        },
    )
    assert evaluate_criterion("pass", worse.grades.pass_[0], worse, [mlp, act], Submission()).met is False


def test_a_max_criterion_is_not_met_when_both_policies_fall_short() -> None:
    # Adversarial: two weak policies do not add up to a pass, 38/100 is just under a 0.30 lower bound.
    rubric = _best_of(0.30)
    mlp = _policy("mlp", _suite("nominal", _outcomes(38, 100)))
    act = _policy("act", _suite("nominal", _outcomes(20, 100)))
    result = evaluate_criterion("pass", rubric.grades.pass_[0], rubric, [mlp, act], Submission())
    assert result.met is False
    assert "0.29 not ≥ 0.30" in result.detail


def test_min_and_mean_over_policies() -> None:
    mlp = _policy("mlp", _suite("nominal", _outcomes(16, 20)))
    act = _policy("act", _suite("nominal", _outcomes(8, 20, start=50)))
    low = {"min": 8 / 20, "mean": 12 / 20, "max": 16 / 20}
    for aggregate, expected in low.items():
        rubric = _rubric(
            policies=["mlp", "act"],
            grades={
                "pass": [
                    {
                        "suite": "nominal",
                        "metric": "success_rate",
                        "op": ">=",
                        "value": 0.5,
                        "policies": ["mlp", "act"],
                        "aggregate": aggregate,
                    }
                ]
            },
        )
        result = evaluate_criterion("pass", rubric.grades.pass_[0], rubric, [mlp, act], Submission())
        assert result.observed == pytest.approx(expected), aggregate
        assert result.met is (expected >= 0.5)


def test_a_max_criterion_needs_every_listed_policy_graded() -> None:
    # Adversarial: handing in only the stronger policy cannot pass a criterion over both.
    rubric = _best_of(0.30)
    mlp = _policy("mlp", _suite("nominal", _outcomes(90, 100)))
    result = evaluate_criterion("pass", rubric.grades.pass_[0], rubric, [mlp], Submission())
    assert (result.met, result.observed) == (False, None)
    assert "policy `act` was not graded" in result.detail
    missing_suite = evaluate_criterion(
        "pass",
        rubric.grades.pass_[0],
        rubric,
        [mlp, _policy("act", _suite("hard", _outcomes(1, 1)))],
        Submission(),
    )
    assert missing_suite.met is False
    assert "suite `nominal` was not run for policy `act`" in missing_suite.detail


@pytest.mark.parametrize(
    "shape",
    [{"suites": ["nominal", "hard"]}, {"suite": "nominal", "group_by": "route"}],
    ids=["suites", "group_by"],
)
def test_a_criterion_over_policies_takes_one_suite_and_no_groups(shape: dict[str, object]) -> None:
    """`max` over every suite of every policy would be the best single suite, not the better policy."""
    with pytest.raises(ValidationError, match="cannot be used with `suites` or `group_by`"):
        MetricCriterion.model_validate(
            {
                "metric": "success_rate",
                "op": ">=",
                "value": 0.5,
                "policies": ["mlp", "act"],
                "aggregate": "max",
            }
            | shape
        )


def _checkpoint(name: str, sha: str, inputs: list[str] | None, *suites: SuiteResult) -> PolicyRecord:
    summary: dict[str, Any] = {} if inputs is None else {"inputs": inputs}
    return PolicyRecord(
        id=name, kind="lerobot_checkpoint", ref=f"outputs/{name}", checkpoint_sha256=sha * 64,
        config_summary=summary, suites=list(suites),
    )  # fmt: skip


def test_a_comparison_of_one_checkpoint_with_itself_is_not_met() -> None:
    rubric = _rubric(
        policies=["mlp", "act"],
        grades={"pass": [{"artifact": "cmp"}]},
        artifacts=[{"id": "cmp", "kind": "comparison", "policies": ["mlp", "act"], "suites": ["nominal"]}],
    )
    suite = _suite("nominal", _outcomes(5, 10))
    same = [_checkpoint("mlp", "a", None, suite), _checkpoint("act", "a", None, suite)]
    result = evaluate_grade(rubric, same, Submission()).criteria[0]
    assert result.met is False
    assert "same checkpoint (weights aaaaaaaaaaaa…)" in result.detail
    different = [_checkpoint("mlp", "a", None, suite), _checkpoint("act", "b", None, suite)]
    assert evaluate_grade(rubric, different, Submission()).criteria[0].met is True
    # Policies that are not checkpoints have no hash and are never "the same checkpoint".
    assert (
        evaluate_grade(rubric, [_policy("mlp", suite), _policy("act", suite)], Submission()).level == "pass"
    )


WRIST: Final = "observation.images.wrist"
FRONT: Final = "observation.images.front"


def _ablation_rubric() -> Rubric:
    artifact = {
        "id": "wrist_ablation", "kind": "comparison", "policies": ["both", "front_only"],
        "suites": ["nominal"], "ablated_cameras": ["wrist"],
    }  # fmt: skip
    return _rubric(
        policies=["both", "front_only"],
        policy_inputs=["state", "front", "wrist"],
        grades={"pass": [{"artifact": "wrist_ablation"}]},
        artifacts=[artifact],
    )


def test_an_ablation_needs_the_second_policy_to_lack_the_camera_the_first_reads() -> None:
    rubric = _ablation_rubric()
    suite = _suite("nominal", _outcomes(5, 10))
    both = _checkpoint("both", "a", ["observation.state", FRONT, WRIST], suite)
    front_only = _checkpoint("front_only", "b", ["observation.state", FRONT], suite)
    met = evaluate_grade(rubric, [both, front_only], Submission()).criteria[0]
    assert met.met is True
    assert met.detail.endswith("; `front_only` reads no `wrist` camera")

    wrist_too = _checkpoint("front_only", "b", ["observation.state", FRONT, WRIST], suite)
    result = evaluate_grade(rubric, [both, wrist_too], Submission()).criteria[0]
    assert result.met is False
    assert "`front_only` reads the `wrist` camera, but this comparison removes it" in result.detail

    no_wrist = _checkpoint("both", "a", ["observation.state", FRONT], suite)
    result = evaluate_grade(rubric, [no_wrist, front_only], Submission()).criteria[0]
    assert result.met is False
    assert "`both` does not read the `wrist` camera" in result.detail


def test_an_ablation_cannot_be_checked_without_declared_inputs() -> None:
    rubric = _ablation_rubric()
    suite = _suite("nominal", _outcomes(5, 10))
    both = _checkpoint("both", "a", ["observation.state", FRONT, WRIST], suite)
    unknown = _policy("front_only", suite)  # an expert or code policy: no checkpoint card
    result = evaluate_grade(rubric, [both, unknown], Submission()).criteria[0]
    assert result.met is False
    assert "cannot tell which cameras `front_only` reads" in result.detail
    garbled = _checkpoint("front_only", "b", None, suite)
    garbled = garbled.model_copy(update={"config_summary": {"inputs": "observation.state"}})
    assert "cannot tell" in evaluate_grade(rubric, [both, garbled], Submission()).criteria[0].detail


def test_a_rubric_cannot_ablate_a_camera_twice() -> None:
    artifact = {
        "id": "cmp", "kind": "comparison", "policies": ["a", "b"], "suites": ["nominal"],
        "ablated_cameras": ["wrist", "wrist"],
    }  # fmt: skip
    with pytest.raises(ValueError, match="lists a camera twice"):
        _rubric(
            policies=["a", "b"], policy_inputs=["state", "wrist"],
            artifacts=[artifact], grades={"pass": [{"artifact": "cmp"}]},
        )  # fmt: skip


def test_an_ablation_reads_the_cameras_actually_fed_after_a_rename_map() -> None:
    rubric = _ablation_rubric()
    suite = _suite("nominal", _outcomes(5, 10))
    both = _checkpoint("both", "a", ["observation.state", FRONT, WRIST], suite)
    # A "front-only" checkpoint whose second camera is called cam2, fed the wrist camera through a rename map.
    renamed = _checkpoint("front_only", "b", ["observation.state", FRONT, "observation.images.cam2"], suite)
    renamed = renamed.model_copy(
        update={"config_summary": {**renamed.config_summary, "cameras": ["front", "wrist"]}}
    )
    result = evaluate_grade(rubric, [both, renamed], Submission()).criteria[0]
    assert result.met is False
    assert "reads the `wrist` camera" in result.detail
    # And an honest two-camera policy that names its cameras differently is not refused.
    honest = _checkpoint(
        "both", "a", ["observation.state", "observation.images.top", "observation.images.hand"], suite
    )
    honest = honest.model_copy(
        update={"config_summary": {**honest.config_summary, "cameras": ["front", "wrist"]}}
    )
    front_only = _checkpoint("front_only", "c", ["observation.state", FRONT], suite)
    assert evaluate_grade(rubric, [honest, front_only], Submission()).criteria[0].met is True


def test_an_ablation_of_two_cameras_and_an_unknown_first_policy() -> None:
    artifact = {
        "id": "cmp", "kind": "comparison", "policies": ["both", "none"], "suites": ["nominal"],
        "ablated_cameras": ["front", "wrist"],
    }  # fmt: skip
    rubric = _rubric(
        policies=["both", "none"], policy_inputs=["state", "front", "wrist"],
        artifacts=[artifact], grades={"pass": [{"artifact": "cmp"}]},
    )  # fmt: skip
    suite = _suite("nominal", _outcomes(5, 10))
    both = _checkpoint("both", "a", ["observation.state", FRONT, WRIST], suite)
    blind = _checkpoint("none", "b", ["observation.state"], suite)
    assert evaluate_grade(rubric, [both, blind], Submission()).criteria[0].met is True
    half = _checkpoint("none", "b", ["observation.state", WRIST], suite)
    assert (
        "`none` reads the `wrist` camera"
        in evaluate_grade(rubric, [both, half], Submission()).criteria[0].detail
    )
    unknown = _policy("both", suite)
    detail = evaluate_grade(rubric, [unknown, blind], Submission()).criteria[0].detail
    assert "cannot tell which cameras `both` reads" in detail


def test_a_rubric_cannot_ablate_a_camera_its_policies_never_see() -> None:
    artifact = {
        "id": "cmp", "kind": "comparison", "policies": ["a", "b"], "suites": ["nominal"],
        "ablated_cameras": ["wrist"],
    }  # fmt: skip
    with pytest.raises(ValueError, match="`wrist` is not in the rubric's `policy_inputs`"):
        _rubric(
            policies=["a", "b"], policy_inputs=["state", "front"],
            artifacts=[artifact], grades={"pass": [{"artifact": "cmp"}]},
        )  # fmt: skip


def test_shown_numbers_differ_whenever_the_values_do() -> None:
    # Regression: 17/21's Wilson bound 0.5999944 against 0.6 read "0.6000 not ≥ 0.6000".
    from benchtop_grade.scoring import _shown

    assert _shown(0.5999943530979508, 0.6) == ("0.59999", "0.60000")
    assert _shown(0.55, 0.6) == ("0.55", "0.60")
    assert _shown(0.6, 0.6) == ("0.60", "0.60")
    left, right = _shown(0.6 - 1e-13, 0.6)
    assert left != right
