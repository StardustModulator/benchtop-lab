# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`results.json` models: summaries match their episodes, comparisons their suites, grades their criteria."""

import json
import math
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_core.stats import Interval, newcombe_interval, wilson_interval
from benchtop_grade.models import (
    ArtifactCriterion,
    CheckCriterion,
    Criterion,
    CriterionResult,
    EpisodeMetrics,
    EpisodeRecord,
    Grade,
    GradeLevel,
    MetricCriterion,
    PolicyRecord,
    ReflectionCriterion,
    Results,
    SuiteResult,
    achieved_level,
)

STAGES = ("reach", "grasp", "transport", "place", "release")
SHA = "0" * 64

FINGERPRINT = EnvironmentFingerprint(
    os="Linux",
    os_release="6.12",
    machine="x86_64",
    python="3.12.8",
    python_implementation="CPython",
    cpu="",
    cpu_count=8,
    ram_gb=31.3,
    torch_device="cpu",
    gpu=None,
    mujoco_gl="egl",
    packages={"benchtop-grade": "0.1.0.dev0", "mujoco": "4.0.0"},
    git_commit=None,
)


def episode(seed: int, *, success: bool, stage: str | None = None, **fields: Any) -> EpisodeRecord:
    if success:
        fields.setdefault("metrics", EpisodeMetrics(time_to_success=4.2, path_length_m=0.8, drops=0))
        return EpisodeRecord(seed=seed, success=True, stage_reached=stage or STAGES[-1], steps=126, **fields)
    fields.setdefault("failure_category", "missed_grasp")
    return EpisodeRecord(seed=seed, success=False, stage_reached=stage or "grasp", steps=450, **fields)


def summary(episodes: list[EpisodeRecord], suite_id: str = "nominal", **overrides: Any) -> dict[str, Any]:
    """The fields of a SuiteResult that agree with `episodes`, before `overrides`."""
    n = len(episodes)
    successes = sum(e.success for e in episodes)
    rate = successes / n
    interval = wilson_interval(successes, n)
    index = {stage: i for i, stage in enumerate(STAGES)}
    reached = [index[e.stage_reached] for e in episodes if e.stage_reached is not None]
    fields: dict[str, Any] = {
        "suite_id": suite_id,
        "task": "pick_place",
        "split": "exam",
        "n": n,
        "successes": successes,
        "rate": rate,
        "lb95": interval.low,
        "ub95": interval.high,
        "stage_funnel": [
            {"stage": stage, "entered": sum(r >= i for r in reached)} for i, stage in enumerate(STAGES)
        ],
        "taxonomy_counts": dict(Counter(e.failure_category for e in episodes if e.failure_category)),
        "episodes": episodes,
    }
    return fields | overrides


def suite_result(seeds: Iterable[int] = range(10), *, fail_every: int = 3, **overrides: Any) -> SuiteResult:
    episodes = [episode(seed, success=bool(seed % fail_every)) for seed in seeds]
    return SuiteResult.model_validate(summary(episodes, **overrides))


def policy(policy_id: str = "act_state", **overrides: Any) -> PolicyRecord:
    fields: dict[str, Any] = {
        "id": policy_id,
        "kind": "lerobot_checkpoint",
        "ref": "outputs/train/act_state/checkpoints/last/pretrained_model",
        "checkpoint_sha256": SHA,
        "config_summary": {"type": "act", "chunk_size": 100, "inputs": ["state"]},
        "suites": [suite_result()],
    }
    return PolicyRecord.model_validate(fields | overrides)


PASS_CRITERION = MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.4)


def grade(*met: tuple[GradeLevel, bool]) -> Grade:
    criteria = [CriterionResult(level=level, criterion=PASS_CRITERION, met=ok) for level, ok in met]
    return Grade(level=achieved_level(criteria), criteria=criteria)


def results(**overrides: Any) -> Results:
    fields: dict[str, Any] = {
        "project": "p3_first_policy",
        "rubric_sha256": SHA,
        "created_at_utc": datetime(2026, 11, 29, 16, 30, tzinfo=UTC),
        "benchtop_version": "0.1.0.dev0",
        "sim_version": "0.1.0.dev0",
        "task_versions": {"pick_place": 1},
        "exam_salt": "p3_first_policy",
        "seed_list_sha256": SHA,
        "official": True,
        "fingerprint": FINGERPRINT,
        "policies": [policy()],
        "grade": grade(("pass", True)),
    }
    return Results.model_validate(fields | overrides)


def comparison(**overrides: Any) -> dict[str, Any]:
    suite = suite_result()
    rate = suite.rate
    interval = newcombe_interval(suite.successes, suite.n, suite.successes, suite.n)
    fields: dict[str, Any] = {
        "suite_id": "nominal",
        "policy_a": "act_state",
        "policy_b": "mlp_bc",
        "rate_a": rate,
        "rate_b": rate,
        "diff": 0.0,
        "diff_lb95": interval.low,
        "diff_ub95": interval.high,
    }
    return fields | overrides


class TestValidResults:
    def test_round_trip_through_json(self) -> None:
        original = results()
        assert Results.model_validate_json(original.model_dump_json()) == original

    def test_summary_matches_episodes(self) -> None:
        suite = suite_result()
        assert (suite.n, suite.successes) == (10, 6)
        assert [(row.stage, row.entered) for row in suite.stage_funnel] == [
            ("reach", 10),
            ("grasp", 10),
            ("transport", 6),
            ("place", 6),
            ("release", 6),
        ]
        assert suite.taxonomy_counts == {"missed_grasp": 4}
        assert suite.seeds == frozenset(range(10))

    def test_lookups(self) -> None:
        run = results()
        record = run.policy("act_state")
        assert record is not None
        assert record.suite("nominal") is not None
        assert record.suite("mass") is None
        assert run.policy("mlp_bc") is None

    def test_created_at_is_normalised_to_utc(self) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        run = results(created_at_utc=datetime(2026, 11, 29, 22, 0, tzinfo=ist))
        assert run.created_at_utc == datetime(2026, 11, 29, 16, 30, tzinfo=UTC)
        assert run.created_at_utc.utcoffset() == timedelta(0)
        assert '"created_at_utc":"2026-11-29T16:30:00Z"' in run.model_dump_json()

    def test_comparison_of_two_policies_on_the_same_seeds(self) -> None:
        run = results(policies=[policy(), policy("mlp_bc")], comparisons=[comparison()])
        assert run.comparisons[0].diff == 0.0

    def test_zero_counts_may_be_listed_in_the_taxonomy(self) -> None:
        episodes = [episode(seed, success=bool(seed % 3)) for seed in range(6)]
        counts = {"missed_grasp": 2, "jitter": 0}
        assert SuiteResult.model_validate(summary(episodes, taxonomy_counts=counts)).taxonomy_counts == counts

    def test_unclassified_failures_are_allowed(self) -> None:
        episodes = [episode(0, success=False, failure_category=None), episode(1, success=True)]
        suite = SuiteResult.model_validate(summary(episodes, taxonomy_counts={}))
        assert suite.taxonomy_counts == {}

    def test_empty_funnel_when_no_episode_reached_a_stage(self) -> None:
        episodes = [
            EpisodeRecord(seed=seed, success=False, stage_reached=None, steps=450) for seed in range(3)
        ]
        suite = SuiteResult.model_validate(summary(episodes, stage_funnel=[]))
        assert suite.stage_funnel == []

    def test_funnel_order_comes_from_the_list_not_from_key_order(self) -> None:
        """Regression: a JSON tool that sorts object keys must not make a valid file invalid."""
        suite = suite_result()
        resorted = SuiteResult.model_validate(
            json.loads(json.dumps(suite.model_dump(mode="json"), sort_keys=True))
        )
        assert resorted == suite

    def test_practice_run(self) -> None:
        assert results(official=False).official is False


def _funnel(*entered: int) -> list[dict[str, Any]]:
    return [{"stage": stage, "entered": count} for stage, count in zip(STAGES, entered, strict=False)]


class TestInvalidSuiteResult:
    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({"n": 11}, "n is 11 but 10 episodes are recorded"),
            ({"successes": 7}, "successes is 7 but 6 episodes succeeded"),
            ({"rate": 0.65}, "rate is 0.65 but successes / n is 0.6"),
            ({"lb95": 0.7, "ub95": 0.9}, "does not contain the rate 0.6"),
            ({"taxonomy_counts": {"missed_grasp": 3}}, "taxonomy_counts"),
            ({"taxonomy_counts": {"missed_grasp": 4, "jitter": 1}}, "taxonomy_counts"),
            ({"stage_funnel": _funnel(10, 9, 6, 6, 6)}, "stage_funnel does not match the episodes"),
            ({"stage_funnel": _funnel(10, 10)}, "not in stage_funnel"),
            ({"stage_funnel": []}, "stage_funnel is empty but episodes reached stages"),
            (
                {"stage_funnel": [*_funnel(10, 10, 6, 6, 6), {"stage": "reach", "entered": 10}]},
                "more than once",
            ),
            (
                {"stage_funnel": [*_funnel(10, 10, 6, 6, 6), {"stage": "celebrate", "entered": 0}]},
                "last stage",
            ),
            ({"n": 0}, "greater than or equal to 1"),
            ({"rate": 1.5}, "less than or equal to 1"),
            ({"task": "pour"}, "Input should be"),
            ({"perturbation": {"family": "wind", "severity": 1}}, "Input should be"),
        ],
    )
    def test_inconsistent_summary_is_refused(self, overrides: dict[str, Any], expected: str) -> None:
        episodes = [episode(seed, success=bool(seed % 3)) for seed in range(10)]
        with pytest.raises(ValidationError, match=expected.replace("(", r"\(").replace(".", r"\.")):
            SuiteResult.model_validate(summary(episodes, **overrides))

    def test_repeated_seed_is_refused(self) -> None:
        episodes = [episode(1, success=True), episode(1, success=True)]
        with pytest.raises(ValidationError, match="seed appears more than once"):
            SuiteResult.model_validate(summary(episodes))

    def test_corrupt_episode_count_is_reported_not_crashed_on(self) -> None:
        episodes = [episode(seed, success=bool(seed % 3)) for seed in range(10)]
        with pytest.raises(ValidationError, match=f"n is {10**16} but 10 episodes are recorded"):
            SuiteResult.model_validate(summary(episodes, n=10**16))

    def test_more_successes_than_n_lists_every_problem_instead_of_crashing(self) -> None:
        # successes > n would make the Wilson recomputation raise; the count problems are reported instead.
        episodes = [episode(seed, success=bool(seed % 3)) for seed in range(10)]
        with pytest.raises(ValidationError) as caught:
            SuiteResult.model_validate(summary(episodes, n=3))
        message = str(caught.value)
        assert "n is 3 but 10 episodes are recorded" in message
        assert "Wilson" not in message
        assert "impossible for the run" not in message


SIX_OF_TEN = wilson_interval(6, 10)
COUNTS = st.integers(1, 60).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n)))
"""(episodes, successes) pairs, every success count from 0 to n."""


def four_decimals(interval: Interval, rounding: str) -> tuple[float, float]:
    """Round an interval to four decimals, to the nearest or outward (lower bound down, upper bound up)."""
    if rounding == "nearest":
        return round(interval.low, 4), round(interval.high, 4)
    return math.floor(interval.low * 1e4) / 1e4, math.ceil(interval.high * 1e4) / 1e4


def suite_of(successes: int, n: int, **overrides: Any) -> SuiteResult:
    episodes = [episode(seed, success=seed < successes) for seed in range(n)]
    return SuiteResult.model_validate(summary(episodes, **overrides))


class TestRecomputedWilsonBounds:
    """Stored bounds must be the Wilson interval of the counts (ADR-013's deferred check, done in S24)."""

    @staticmethod
    def suite(lb95: float, ub95: float) -> SuiteResult:
        episodes = [episode(seed, success=bool(seed % 3)) for seed in range(10)]
        return SuiteResult.model_validate(summary(episodes, lb95=lb95, ub95=ub95))

    @pytest.mark.parametrize(
        ("lb95", "ub95"),
        [
            (SIX_OF_TEN.low, SIX_OF_TEN.high),
            (round(SIX_OF_TEN.low, 4), round(SIX_OF_TEN.high, 4)),
            (math.floor(SIX_OF_TEN.low * 1e4) / 1e4, math.ceil(SIX_OF_TEN.high * 1e4) / 1e4),
            (SIX_OF_TEN.low + 0.9e-4, SIX_OF_TEN.high - 0.9e-4),
        ],
        ids=["exact", "nearest-4dp", "outward-4dp", "just-under-tolerance"],
    )
    def test_exact_and_four_decimal_bounds_are_accepted(self, lb95: float, ub95: float) -> None:
        assert self.suite(lb95, ub95).lb95 == lb95

    @pytest.mark.parametrize(
        ("lb95", "ub95"),
        [
            (SIX_OF_TEN.low + 0.001, SIX_OF_TEN.high),
            (SIX_OF_TEN.low, SIX_OF_TEN.high - 0.0002),
            (SIX_OF_TEN.low + 1.5e-4, SIX_OF_TEN.high),
            (wilson_interval(6, 10, 0.9).low, wilson_interval(6, 10, 0.9).high),
            (0.6 - 1.96 * math.sqrt(0.6 * 0.4 / 10), 0.6 + 1.96 * math.sqrt(0.6 * 0.4 / 10)),
        ],
        ids=["edited-lower", "edited-upper", "just-over-tolerance", "90-percent", "wald"],
    )
    def test_other_bounds_are_refused_with_the_right_ones(self, lb95: float, ub95: float) -> None:
        expected = (
            r"the 95% Wilson interval of 6/10 is \[0\.3127, 0\.8318\] \(edited, or computed with another "
            r"method or confidence level\); recompute it with "
            r"`benchtop_core\.stats\.wilson_interval\(6, 10\)`"
        )
        with pytest.raises(ValidationError, match=expected):
            self.suite(lb95, ub95)

    @pytest.mark.parametrize("rounding", ["nearest", "outward"])
    @settings(derandomize=True, deadline=None)
    @given(counts=COUNTS)
    def test_four_decimal_rounding_is_always_accepted(self, rounding: str, counts: tuple[int, int]) -> None:
        n, successes = counts
        lb95, ub95 = four_decimals(wilson_interval(successes, n), rounding)
        assert suite_of(successes, n, lb95=lb95, ub95=ub95).successes == successes


SIX_MINUS_FIVE = newcombe_interval(6, 10, 5, 10)


class TestRecomputedNewcombeBounds:
    """A comparison's bounds must be the Newcombe interval of both suites' counts (6/10 minus 5/10 here)."""

    @staticmethod
    def compare(diff_lb95: float, diff_ub95: float, **overrides: Any) -> Results:
        other = policy("mlp_bc", suites=[suite_result(fail_every=2)])
        fields = {"rate_b": 0.5, "diff": 0.6 - 0.5, "diff_lb95": diff_lb95, "diff_ub95": diff_ub95}
        return results(policies=[policy(), other], comparisons=[comparison(**fields | overrides)])

    @pytest.mark.parametrize(
        ("lb", "ub"),
        [
            (SIX_MINUS_FIVE.low, SIX_MINUS_FIVE.high),
            (round(SIX_MINUS_FIVE.low, 4), round(SIX_MINUS_FIVE.high, 4)),
            (math.floor(SIX_MINUS_FIVE.low * 1e4) / 1e4, math.ceil(SIX_MINUS_FIVE.high * 1e4) / 1e4),
        ],
        ids=["exact", "nearest-4dp", "outward-4dp"],
    )
    def test_exact_and_four_decimal_bounds_are_accepted(self, lb: float, ub: float) -> None:
        assert self.compare(lb, ub).comparisons[0].diff_lb95 == lb

    @pytest.mark.parametrize(
        ("lb", "ub"),
        [
            (SIX_MINUS_FIVE.low - 0.001, SIX_MINUS_FIVE.high),
            (SIX_MINUS_FIVE.low, SIX_MINUS_FIVE.high + 0.0002),
            (-SIX_MINUS_FIVE.high, -SIX_MINUS_FIVE.low),
            (newcombe_interval(6, 10, 5, 10, 0.9).low, newcombe_interval(6, 10, 5, 10, 0.9).high),
            (0.1 - 1.96 * math.sqrt(0.6 * 0.4 / 10 + 0.5 * 0.5 / 10), 0.1 + 1.96 * math.sqrt(0.049)),
        ],
        ids=["edited-lower", "edited-upper", "b-minus-a", "90-percent", "wald"],
    )
    def test_other_bounds_are_refused_with_the_right_ones(self, lb: float, ub: float) -> None:
        expected = (
            r"comparisons\[0\]: comparison on `nominal`: \[diff_lb95, diff_ub95\] is .* "
            r"but the 95% Newcombe interval of 6/10 minus 5/10 is "
            rf"\[{SIX_MINUS_FIVE.low:.4f}, {SIX_MINUS_FIVE.high:.4f}\] "
            r"\(edited, or computed with another method or confidence level\); recompute it with "
            r"`benchtop_core\.stats\.newcombe_interval\(6, 10, 5, 10\)`"
        )
        with pytest.raises(ValidationError, match=expected):
            self.compare(lb, ub)

    @pytest.mark.parametrize("rounding", ["nearest", "outward"])
    @settings(derandomize=True, deadline=None, max_examples=50)
    @given(a=COUNTS, b_successes=st.integers(0, 60))
    def test_four_decimal_rounding_is_always_accepted(
        self, rounding: str, a: tuple[int, int], b_successes: int
    ) -> None:
        n, successes_a = a
        successes_b = min(b_successes, n)
        lb, ub = four_decimals(newcombe_interval(successes_a, n, successes_b, n), rounding)
        suites = [suite_of(successes_a, n), suite_of(successes_b, n)]
        fields = {
            "rate_a": suites[0].rate,
            "rate_b": suites[1].rate,
            "diff": suites[0].rate - suites[1].rate,
            "diff_lb95": lb,
            "diff_ub95": ub,
        }
        compared = results(
            policies=[policy(suites=[suites[0]]), policy("mlp_bc", suites=[suites[1]])],
            comparisons=[comparison(**fields)],
        )
        assert compared.comparisons[0].diff_lb95 == lb

    def test_reversed_comparison_takes_the_reversed_interval(self) -> None:
        reverse = newcombe_interval(5, 10, 6, 10)
        compared = self.compare(
            reverse.low,
            reverse.high,
            policy_a="mlp_bc",
            policy_b="act_state",
            rate_a=0.5,
            rate_b=0.6,
            diff=-0.1,
        )
        assert compared.comparisons[0].diff_ub95 == pytest.approx(-SIX_MINUS_FIVE.low)


class TestInvalidEpisode:
    def test_success_cannot_have_a_failure_category(self) -> None:
        with pytest.raises(ValidationError, match="succeeded but has failure category"):
            episode(1, success=True, failure_category="jitter")

    def test_success_must_reach_a_stage(self) -> None:
        with pytest.raises(ValidationError, match="succeeded but reached no stage"):
            EpisodeRecord(seed=1, success=True, stage_reached=None, steps=10)

    def test_failure_cannot_have_a_time_to_success(self) -> None:
        with pytest.raises(ValidationError, match="failed but has a time_to_success"):
            episode(1, success=False, metrics=EpisodeMetrics(time_to_success=3.0))

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            ({"seed": -1}, "greater than or equal to 0"),
            ({"seed": 2**63}, "less than"),
            ({"steps": -1}, "greater than or equal to 0"),
            ({"failure_category": "fell_over"}, "Input should be"),
            ({"video": "/runs/episode.mp4"}, "must be relative"),
            ({"video": "../episode.mp4"}, "must stay inside"),
            ({"metrics": {"path_length_m": float("nan")}}, "finite number"),
            ({"metrics": {"path_length_m": -0.1}}, "greater than or equal to 0"),
            ({"metrics": {"route": "Left"}}, "String should match pattern"),
            ({"metrics": {"speed": 1.0}}, "Extra inputs are not permitted"),
            ({"instruction": ""}, "at least 1 character"),
        ],
    )
    def test_field_constraints(self, fields: dict[str, Any], expected: str) -> None:
        base: dict[str, Any] = {"seed": 1, "success": False, "stage_reached": "grasp", "steps": 10}
        with pytest.raises(ValidationError, match=expected):
            EpisodeRecord.model_validate(base | fields)


class TestInvalidResults:
    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({"policies": []}, r"a run that graded no policy \(checks only\) has no task_versions"),
            ({"policies": [policy(), policy()]}, "policies lists a policy more than once"),
            ({"task_versions": {}}, "task_versions has no version for pick_place"),
            ({"task_versions": {"pick_place": 0}}, "greater than or equal to 1"),
            ({"rubric_sha256": "ABC"}, "String should match pattern"),
            ({"seed_list_sha256": "f" * 63}, "String should match pattern"),
            ({"created_at_utc": datetime(2026, 11, 29, 16, 30)}, "timezone"),  # noqa: DTZ001 naive on purpose
            ({"benchtop_version": "dev build"}, "String should match pattern"),
            ({"project": "P3"}, "String should match pattern"),
            ({"exam_salt": ""}, "at least 1 character"),
            ({"grade": {"level": "merit", "criteria": []}}, "earn `fail`"),
        ],
    )
    def test_field_and_consistency_errors(self, overrides: dict[str, Any], expected: str) -> None:
        with pytest.raises(ValidationError, match=expected):
            results(**overrides)

    def test_newer_schema_version_is_refused(self) -> None:
        data = results().model_dump(mode="json")
        data["schema_version"] = 2
        with pytest.raises(ValidationError, match="newer Benchtop Lab"):
            Results.model_validate(data)

    @pytest.mark.parametrize(
        "ref",
        [
            "/home/learner/ckpt",
            "~/ckpt",
            "C:\\Users\\me\\ckpt",
            "D:/ckpt",
            "\\\\server\\share",
            "file:///ckpt",
        ],
    )
    def test_absolute_policy_refs_are_refused(self, ref: str) -> None:
        with pytest.raises(ValidationError, match="is an absolute path"):
            policy(ref=ref)

    @pytest.mark.parametrize(
        "ref", ["lerobot/act_so101", "outputs/ckpt", "my_pkg.policies:Expert", "pick_place"]
    )
    def test_relative_refs_hub_ids_and_callables_are_accepted(self, ref: str) -> None:
        assert policy(ref=ref).ref == ref

    def test_policy_with_repeated_suite_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="more than one result for a suite"):
            policy(suites=[suite_result(), suite_result()])

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({"policy_b": "act_state"}, "compares `act_state` with itself"),
            ({"diff": 0.1}, "diff 0.1 is not rate_a - rate_b"),
            ({"diff_lb95": 0.05, "diff_ub95": 0.3}, "does not contain diff"),
            ({"policy_b": "ghost"}, "policy `ghost` has no result on that suite"),
            ({"suite_id": "mass"}, "policy `act_state` has no result on that suite"),
            ({"rate_a": 0.5, "rate_b": 0.5}, "rate of `act_state` is 0.5 but its suite result says 0.6"),
            ({"diff": 1.5}, "less than or equal to 1"),
        ],
    )
    def test_inconsistent_comparisons_are_refused(self, overrides: dict[str, Any], expected: str) -> None:
        with pytest.raises(ValidationError, match=expected):
            results(policies=[policy(), policy("mlp_bc")], comparisons=[comparison(**overrides)])

    def test_comparison_on_different_seeds_is_refused(self) -> None:
        other = policy("mlp_bc", suites=[suite_result(range(10, 20), fail_every=10)])
        rate_b = other.suites[0].rate
        with pytest.raises(ValidationError, match="ran different seeds"):
            results(
                policies=[policy(), other],
                comparisons=[comparison(rate_b=rate_b, diff=0.6 - rate_b, diff_lb95=-0.9, diff_ub95=0.9)],
            )

    def test_reversed_pair_counts_as_the_same_comparison(self) -> None:
        reverse = comparison(policy_a="mlp_bc", policy_b="act_state", rate_a=0.6, rate_b=0.6)
        with pytest.raises(ValidationError, match="compared twice"):
            results(policies=[policy(), policy("mlp_bc")], comparisons=[comparison(), reverse])

    def test_official_must_be_stated(self) -> None:
        data = results().model_dump(mode="json")
        del data["official"]
        with pytest.raises(ValidationError, match="official"):
            Results.model_validate(data)

    def test_repeated_comparison_is_refused(self) -> None:
        with pytest.raises(ValidationError, match=r"comparisons\[1\]: the same suite and pair of policies"):
            results(policies=[policy(), policy("mlp_bc")], comparisons=[comparison(), comparison()])


class TestGradeLevels:
    @pytest.mark.parametrize(
        ("met", "expected"),
        [
            ([], "fail"),
            ([("pass", False)], "fail"),
            ([("pass", True)], "pass"),
            ([("pass", True), ("pass", False)], "fail"),
            ([("pass", True), ("merit", True)], "merit"),
            ([("pass", True), ("merit", False), ("distinction", True)], "pass"),
            ([("pass", False), ("merit", True), ("distinction", True)], "fail"),
            ([("pass", True), ("merit", True), ("distinction", True)], "distinction"),
            ([("pass", True), ("distinction", True)], "pass"),
            ([("merit", True)], "fail"),
        ],
    )
    def test_levels_are_cumulative(self, met: list[tuple[GradeLevel, bool]], expected: str) -> None:
        assert grade(*met).level == expected

    def test_level_must_agree_with_the_criteria(self) -> None:
        criteria = [CriterionResult(level="pass", criterion=ArtifactCriterion(artifact="plot"), met=False)]
        with pytest.raises(
            ValidationError, match="grade level is `pass` but the criterion results earn `fail`"
        ):
            Grade(level="pass", criteria=criteria)

    @pytest.mark.parametrize(
        ("criterion", "observed", "met"),
        [
            (PASS_CRITERION, 0.5, False),
            (PASS_CRITERION, 0.3, True),
            (CheckCriterion(check="fk_error_mm", op="<", value=1.0), 0.4, False),
            (ReflectionCriterion(reflection="why", min_words=150), 149, True),
        ],
    )
    def test_met_must_agree_with_the_observed_value(
        self, criterion: Criterion, observed: float, met: bool
    ) -> None:
        with pytest.raises(ValidationError, match="but the observed value says"):
            CriterionResult(level="pass", criterion=criterion, met=met, observed=observed)

    @pytest.mark.parametrize(
        ("criterion", "observed", "met"),
        [
            (PASS_CRITERION, 0.4, True),
            (PASS_CRITERION, 0.39, False),
            (CheckCriterion(check="fk_error_mm", op="<", value=1.0), 0.4, True),
            (ReflectionCriterion(reflection="why", min_words=150), 150, True),
            (ArtifactCriterion(artifact="plot"), 0.0, True),
            (PASS_CRITERION, None, True),
        ],
    )
    def test_consistent_criterion_results(
        self, criterion: Criterion, observed: float | None, met: bool
    ) -> None:
        assert CriterionResult(level="pass", criterion=criterion, met=met, observed=observed).met is met

    def test_criterion_results_keep_the_criterion_kind(self) -> None:
        run = results(grade=grade(("pass", True)))
        restored = Results.model_validate_json(run.model_dump_json())
        assert isinstance(restored.grade.criteria[0].criterion, MetricCriterion)

    @given(st.lists(st.tuples(st.sampled_from(["pass", "merit", "distinction"]), st.booleans()), max_size=8))
    def test_meeting_more_criteria_never_lowers_the_grade(self, met: list[tuple[GradeLevel, bool]]) -> None:
        order = ["fail", "pass", "merit", "distinction"]
        before = achieved_level(CriterionResult(level=lv, criterion=PASS_CRITERION, met=ok) for lv, ok in met)
        improved = [(level, True) for level, _ in met]
        after = achieved_level(
            CriterionResult(level=lv, criterion=PASS_CRITERION, met=ok) for lv, ok in improved
        )
        assert order.index(after) >= order.index(before)
