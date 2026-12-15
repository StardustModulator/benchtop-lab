# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Report-card content: number formatting, plain-language statistics and what `build_view` computes."""

from __future__ import annotations

import shlex
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import pytest

from benchtop_core.stats import newcombe_interval, wilson_interval
from benchtop_grade.examples import example_results, example_rubric
from benchtop_grade.models import (
    ArtifactCriterion,
    CheckCriterion,
    MetricCriterion,
    ReflectionCriterion,
    Results,
)
from benchtop_grade.report._format import (
    criterion_text,
    episodes_for_half_width,
    interval,
    min_successes,
    number,
    signed,
)
from benchtop_grade.report.content import ComparisonRow, SuiteRow, target_text
from benchtop_grade.report.view import build_view

if TYPE_CHECKING:
    from pathlib import Path


def with_suites(results: Results, policy: int, **updates: Any) -> Results:
    """A copy of `results` whose policy `policy` has its suites replaced or updated (no revalidation)."""
    policies = list(results.policies)
    policies[policy] = policies[policy].model_copy(update=updates)
    return results.model_copy(update={"policies": policies})


# Formatting -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "text"), [(0.5, "0.50"), (-0.35, "−0.35"), (-0.001, "0.00"), (1.0, "1.00"), (10.0, "10.00")]
)
def test_number_uses_a_true_minus_and_no_negative_zero(value: float, text: str) -> None:
    assert number(value) == text


def test_signed_and_interval_formatting() -> None:
    assert signed(0.35) == "+0.35"
    assert signed(-0.1) == "−0.10"
    assert interval(0.7, 0.97) == "[0.70, 0.97]"
    assert interval(-0.51, 0.08, sign=True) == "[−0.51, +0.08]"


def test_min_successes_matches_the_plan_example_and_is_the_smallest() -> None:
    # PLAN §7.2: on 20 trials a lower bound of at least 0.40 needs at least 13 successes.
    assert min_successes(20, 0.40) == 13
    assert wilson_interval(12, 20).low < 0.40 <= wilson_interval(13, 20).low
    assert min_successes(20, 0.0) == 0


def test_min_successes_is_none_when_the_suite_is_too_small() -> None:
    assert min_successes(3, 0.9) is None


def test_episodes_for_half_width_is_the_first_count_that_reaches_it() -> None:
    needed = episodes_for_half_width(0.5, 100)
    assert needed is not None
    assert needed > 100
    for count, ok in ((needed, True), (needed - 1, False)):
        bounds = wilson_interval(round(0.5 * count), count)
        assert ((bounds.high - bounds.low) / 2 <= 0.05) is ok


def test_episodes_for_half_width_edge_cases() -> None:
    assert episodes_for_half_width(1.0, 2000) == 2000  # already narrow
    assert episodes_for_half_width(0.5, 10, target=0.001) is None  # beyond 10 000 episodes


def test_target_text_says_already_narrow_or_how_many() -> None:
    row = SuiteRow("p", 0, "s", "reach", "exam", "in_distribution", None, 20, 18, 0.9, 0.7, 0.97, 141)
    assert target_text(row) == "≈ 141 episodes"
    assert target_text(replace(row, to_target=20)) == "already within ±0.05"
    assert target_text(replace(row, to_target=None)) == "more than 10,000 episodes"


@pytest.mark.parametrize(
    ("criterion", "text"),
    [
        (
            MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.6),
            "Success lower bound on `nominal` ≥ 0.60",
        ),
        (
            MetricCriterion(suites=["a", "b"], metric="success_rate", op=">", value=0.5, aggregate="min"),
            "Success rate on min over `a`, `b` > 0.50",
        ),
        (
            MetricCriterion(
                suite="n", metric="route_share", op="<=", value=0.8, group_by="route", aggregate="max"
            ),
            "Route share per route (max) on `n` ≤ 0.80",
        ),
        (
            MetricCriterion(suite="n", metric="collision_rate", op="<", value=0.1, policy="act"),
            "Collision rate on `n` for `act` < 0.10",
        ),
        (ArtifactCriterion(artifact="plot"), "Artifact `plot` handed in"),
        (ReflectionCriterion(reflection="why", min_words=1500), "Reflection `why`, at least 1,500 words"),
        (CheckCriterion(check="latency", op="<=", value=33.5), "Check `latency` ≤ 33.5"),
    ],
)
def test_criterion_text(criterion: Any, text: str) -> None:
    assert criterion_text(criterion) == text


# The view -------------------------------------------------------------------------------------------------


def test_intervals_are_recomputed_from_counts() -> None:
    view = build_view(example_results())
    for row in view.suites:
        expected = wilson_interval(row.successes, row.n)
        assert (row.low, row.high) == (expected.low, expected.high)
        assert row.rate == row.successes / row.n
    first = view.suites[0]
    assert (first.policy, first.suite_id, first.successes, first.n) == ("act_state", "nominal", 18, 20)
    assert view.headline == first
    assert [stat.label for stat in view.stats] == [
        "Success · nominal",
        "Lower bound",
        "Criteria met",
        "Episodes",
        "Failures",
    ]
    assert view.stats[2].value == "4 of 5"
    assert view.stats[3].value == "60"
    assert view.failures == 20


def test_grade_and_criteria() -> None:
    view = build_view(example_results(), rubric=example_rubric())
    assert (view.level, view.level_word, view.glyph, view.title) == (
        "merit",
        "Merit",
        "✓",
        "Your first policy",
    )
    assert [c.met for c in view.criteria] == [True, True, True, False, True]
    assert view.criteria[0].thresholds == (("nominal", 0.6, "act_state"),)
    assert view.criteria[1].thresholds == ()
    assert "needs 17 or more successes; this run had 18" in view.threshold_note


def test_without_a_rubric_the_title_is_the_project() -> None:
    view = build_view(example_results())
    assert view.title == "p3_first_policy"
    assert "--submission" in view.reflections_note


def test_threshold_note_for_a_suite_too_small() -> None:
    results = example_results()
    pass_ = results.grade.criteria[0].model_copy(
        update={"criterion": MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.99)}
    )
    grade = results.grade.model_copy(update={"criteria": [pass_]})
    view = build_view(results.model_copy(update={"grade": grade}))
    assert "even 20 successes give a lower bound below 0.99" in view.threshold_note


def test_comparisons_use_newcombe_and_read_plainly() -> None:
    view = build_view(example_results())
    (row,) = view.comparisons
    expected = newcombe_interval(18, 20, 11, 20)
    assert (row.low, row.high) == (expected.low, expected.high)
    assert row.verdict == "`act_state` is better"
    assert ComparisonRow("s", "a", "b", 0.2, 0.5, -0.3, -0.5, -0.1).verdict == "`b` is better"
    assert ComparisonRow("s", "a", "b", 0.5, 0.5, 0.0, -0.2, 0.2).verdict == "No detectable difference"


def test_robustness_against_the_unperturbed_suite_of_the_same_task() -> None:
    view = build_view(example_results())
    assert [(r.policy, r.suite_id, r.baseline) for r in view.robustness] == [
        ("act_state", "mass", "nominal"),
        ("mlp_bc", "mass", "nominal"),
    ]
    first = view.robustness[0]
    expected = newcombe_interval(7, 10, 18, 20)
    assert (first.low, first.high) == (expected.low, expected.high)
    assert first.diff == pytest.approx(0.7 - 0.9)
    assert first.label == "object mass · severity 2"


def test_robustness_on_shared_seeds() -> None:
    """Perturbed suites rerun the baseline's seeds (`suite_seeds` ignores the perturbation)."""
    results = example_results()
    nominal, mass = results.policies[0].suites
    shared = [
        episode.model_copy(update={"seed": base.seed})
        for episode, base in zip(mass.episodes, nominal.episodes, strict=False)
    ]
    results = with_suites(results, 0, suites=[nominal, mass.model_copy(update={"episodes": shared})])
    row = build_view(results).robustness[0]
    expected = newcombe_interval(7, 10, 18, 20)
    assert (row.low, row.high) == (expected.low, expected.high)


def test_robustness_baseline_must_share_the_split() -> None:
    results = example_results()
    nominal, mass = results.policies[0].suites
    val_mass = mass.model_copy(update={"split": "val"})
    results = with_suites(results, 0, suites=[nominal, val_mass])
    assert [r.policy for r in build_view(results).robustness] == ["mlp_bc"]


def test_threshold_note_reads_the_policy_the_criterion_measures() -> None:
    results = example_results()
    criterion = MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.4, policy="mlp_bc")
    result = results.grade.criteria[0].model_copy(update={"criterion": criterion})
    view = build_view(
        results.model_copy(update={"grade": results.grade.model_copy(update={"criteria": [result]})})
    )
    assert "this run had 11." in view.threshold_note
    assert view.criteria[0].thresholds == (("nominal", 0.4, "mlp_bc"),)


def test_no_robustness_without_a_baseline() -> None:
    results = example_results()
    for index in range(2):
        mass = results.policies[index].suites[1]
        results = with_suites(results, index, suites=[mass])
    assert build_view(results).robustness == ()


def test_taxonomy_shares_with_intervals_and_unclassified_failures() -> None:
    results = example_results()
    nominal = results.policies[0].suites[0]
    episodes = list(nominal.episodes)
    failed = next(i for i, e in enumerate(episodes) if not e.success)
    episodes[failed] = episodes[failed].model_copy(update={"failure_category": None})
    results = with_suites(results, 0, suites=[nominal.model_copy(update={"episodes": episodes})])
    view = build_view(results)
    keys = [row.key for row in view.taxonomy]
    assert "unclassified" in keys
    unclassified = view.taxonomy[keys.index("unclassified")]
    assert unclassified.title == "Unclassified"
    assert unclassified.docs_path is None
    act = unclassified.counts[0]
    assert (act.count, act.failures) == (1, 2)
    expected = wilson_interval(1, 2)
    assert (act.low, act.high) == (expected.low, expected.high)
    assert act.share == 0.5
    # Rows are ordered by the primary policy's count, largest first.
    counts = [row.counts[0].count for row in view.taxonomy]
    assert counts == sorted(counts, reverse=True)


def test_funnels_have_one_series_per_policy() -> None:
    view = build_view(example_results())
    assert [f.suite_id for f in view.funnels] == ["nominal", "mass"]
    nominal = view.funnels[0]
    assert nominal.stages == ("reach", "grasp", "transport", "place", "release")
    assert [s.policy for s in nominal.series] == ["act_state", "mlp_bc"]
    assert nominal.series[0].entered[-1] == 18


def test_gallery_interleaves_categories_and_counts_every_failure() -> None:
    view = build_view(example_results(), gallery_limit=6)
    assert len(view.gallery) == 6
    assert view.failures == 20
    first_act = [g.category for g in view.gallery if g.policy == "act_state"]
    assert len(set(first_act)) == len(first_act)  # one of each category before any repeats
    assert all(g.filmed and g.video is None for g in view.gallery)  # recorded, but no files here


def test_gallery_media_paths_are_relative_to_the_report(tmp_path: Path) -> None:
    run = tmp_path / "run"
    videos = run / "artifacts" / "videos"
    videos.mkdir(parents=True)
    for suffix in (".mp4", ".gif", ".png"):
        (videos / f"1018{suffix}").write_bytes(b"x")
    view = build_view(example_results(), run_dir=run, report_dir=tmp_path / "elsewhere")
    item = next(g for g in view.gallery if g.seed == 1018 and g.policy == "act_state")
    assert item.video == "../run/artifacts/videos/1018.mp4"
    assert item.gif == "../run/artifacts/videos/1018.gif"
    assert item.poster == "../run/artifacts/videos/1018.png"
    assert item.poster_file == videos / "1018.png"
    other = next(g for g in view.gallery if g.seed == 1019)
    assert (other.video, other.gif, other.poster, other.poster_file) == (None, None, None, None)


def test_reflections_from_the_rubric_and_answers() -> None:
    view = build_view(
        example_results(),
        rubric=example_rubric(),
        reflections={"scaling_explanation": "More demos help a lot."},
    )
    (answer,) = view.reflections
    assert answer.prompt == "Explain why success changed with the number of demos."
    assert answer.words == 5
    assert view.reflections_note == ""
    missing = build_view(example_results(), rubric=example_rubric(), reflections={})
    assert missing.reflections[0].answer is None
    unread = build_view(example_results(), rubric=example_rubric())
    assert "No reflections.md was found" in unread.reflections_note


def test_answers_to_ids_the_rubric_does_not_ask_are_kept() -> None:
    view = build_view(example_results(), reflections={"extra": "Unprompted."})
    assert [(r.id, r.prompt) for r in view.reflections] == [("extra", None)]


def test_official_reproduction_commands() -> None:
    view = build_view(example_results(), results_path="out dir/results.json")
    grade, verify, report = (command for _, command in view.commands)
    assert shlex.split(grade) == [
        "benchtop",
        "grade",
        "p3_first_policy",
        "--policy",
        "act_state=outputs/train/act_state/checkpoints/last/pretrained_model",
        "--policy",
        "mlp_bc=outputs/train/mlp_bc/checkpoints/last/pretrained_model",
    ]
    assert shlex.split(verify)[-2:] == ["--verify", "out dir/results.json"]
    assert shlex.split(report) == ["benchtop", "report", "out dir/results.json"]


def test_practice_reproduction_commands() -> None:
    results = example_results()
    nominal = results.policies[0].suites[0]
    practice = with_suites(results, 0, suites=[nominal], id="policy", ref="my policy")
    practice = practice.model_copy(update={"official": False, "policies": practice.policies[:1]})
    words = shlex.split(build_view(practice).commands[0][1])
    assert words[3:] == ["--policy", "my policy", "--suites", "nominal", "--episodes", "20"]
    # With the rubric, counts equal to the rubric's need no --episodes.
    words = shlex.split(build_view(practice, rubric=example_rubric()).commands[0][1])
    assert words[3:] == ["--policy", "my policy", "--suites", "nominal"]


def test_threshold_note_when_every_episode_must_succeed() -> None:
    results = example_results()
    pass_ = results.grade.criteria[0].model_copy(
        update={"criterion": MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.83)}
    )
    grade = results.grade.model_copy(update={"criteria": [pass_]})
    view = build_view(results.model_copy(update={"grade": grade}))
    assert "a lower bound of at least 0.83 needs all 20 successes; this run had 18." in view.threshold_note


def test_a_criterion_over_several_policies_reads_and_draws_per_policy() -> None:
    from benchtop_grade.models import MetricCriterion
    from benchtop_grade.report.view import _thresholds

    best = MetricCriterion(
        suite="nominal", metric="success_lb95", op=">=", value=0.3, policies=["mlp", "act"], aggregate="max"
    )
    assert criterion_text(best) == "Success lower bound on `nominal` for the better of `mlp`, `act` ≥ 0.30"
    # The better (or worse) policy is held to the same line, so the chart draws it on both rows ...
    assert _thresholds(best, "mlp") == (("nominal", 0.3, "mlp"), ("nominal", 0.3, "act"))
    worst = best.model_copy(update={"aggregate": "min"})
    assert "for the worse of" in criterion_text(worst)
    assert _thresholds(worst, "mlp") == _thresholds(best, "mlp")
    # ... but no single row has to clear a mean, so none carries it.
    mean = best.model_copy(update={"aggregate": "mean"})
    assert _thresholds(mean, "mlp") == ()
    single = MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.3)
    assert _thresholds(single, "mlp") == (("nominal", 0.3, "mlp"),)


@pytest.mark.parametrize(
    ("aggregate", "expected"),
    [("max", "better policy, `act_state`, had 18."), ("min", "worse policy, `mlp_bc`, had 11.")],
)
def test_threshold_note_over_several_policies_names_the_policy_the_aggregate_picks(
    aggregate: Literal["max", "min"], expected: str
) -> None:
    results = example_results()
    criterion = MetricCriterion(
        suite="nominal",
        metric="success_lb95",
        op=">=",
        value=0.4,
        policies=["mlp_bc", "act_state"],
        aggregate=aggregate,
    )
    result = results.grade.criteria[0].model_copy(update={"criterion": criterion})
    view = build_view(
        results.model_copy(update={"grade": results.grade.model_copy(update={"criteria": [result]})})
    )
    assert "on `nominal`'s 20 episodes a lower bound of at least 0.40 needs" in view.threshold_note
    assert view.threshold_note.endswith(expected)


def test_threshold_note_is_silent_for_a_mean_over_policies_or_a_missing_policy() -> None:
    results = example_results()
    for criterion in (
        MetricCriterion(
            suite="nominal",
            metric="success_lb95",
            op=">=",
            value=0.4,
            policies=["mlp_bc", "act_state"],
            aggregate="mean",
        ),
        MetricCriterion(
            suite="nominal",
            metric="success_lb95",
            op=">=",
            value=0.4,
            policies=["mlp_bc", "other"],
            aggregate="max",
        ),
    ):
        result = results.grade.criteria[0].model_copy(update={"criterion": criterion})
        view = build_view(
            results.model_copy(update={"grade": results.grade.model_copy(update={"criteria": [result]})})
        )
        assert view.threshold_note == ""


def test_threshold_note_skips_a_per_group_lower_bound() -> None:
    # Regression: a per-group bar was explained with the suite's overall counts (the chart skips it too).
    results = example_results()
    per_group = results.grade.criteria[0].model_copy(
        update={
            "criterion": MetricCriterion(
                suite="nominal", metric="success_lb95", op=">=", value=0.5, group_by="route", aggregate="min"
            )
        }
    )
    grade = results.grade.model_copy(update={"criteria": [per_group]})
    assert build_view(results.model_copy(update={"grade": grade})).threshold_note == ""
