# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The report card's "Next experiment": read from the results, honest about its ceiling, and never a re-score.

`snapshots/retry.openui` is also what `npm test` in `tools/report-ui` renders with the real OpenUI parser.
Regenerate it with `BENCHTOP_UPDATE_SNAPSHOTS=1`, then rerun both suites.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from benchtop_core.stats import wilson_interval
from benchtop_grade.examples import example_results
from benchtop_grade.models import (
    FAILURE_CATEGORIES,
    CriterionResult,
    Grade,
    MetricCriterion,
    ReflectionCriterion,
    Results,
    achieved_level,
)
from benchtop_grade.report._retry import _CHANGES, build_retry, retry_program
from benchtop_grade.report._sections import UNCLASSIFIED
from benchtop_grade.report.html import render_html
from benchtop_grade.report.markdown import render_markdown
from benchtop_grade.report.view import build_view

SNAPSHOT = Path(__file__).parent / "snapshots" / "retry.openui"


def graded(*criteria: CriterionResult, results: Results | None = None) -> Results:
    grade = Grade(level=achieved_level(criteria), criteria=list(criteria))
    return (results or example_results()).model_copy(update={"grade": grade})


def unmet(criterion: MetricCriterion, observed: float, level: str = "pass") -> CriterionResult:
    return CriterionResult.model_validate(
        {"level": level, "criterion": criterion, "met": False, "observed": observed, "detail": "measured"}
    )


def test_the_plan_reads_the_gap_and_the_failures_from_the_results() -> None:
    results = example_results()
    before = results.model_dump_json()
    retry = build_retry(results)
    assert retry is not None
    assert retry.level_word == "Distinction"
    (blocker,) = retry.blockers  # the reflection of the same level is met, so it is not listed
    assert blocker.measured == "lower bound 0.70 < 0.80"
    assert blocker.step == "Needs 20 of 20 successes on `nominal`; `act_state` had 18, so 2 more."
    assert [(e.key, e.count, e.failures) for e in retry.experiments] == [
        ("missed_grasp", 1, 2),
        ("dropped_in_transport", 1, 2),
    ]
    first = retry.experiments[0]
    assert first.seeds == "nominal 1018"
    assert "`grasp`" in first.evidence
    low = wilson_interval(19, 20).low
    assert f"19 of 20: a lower bound of {low:.2f}, still short of 0.80" in first.payoff
    assert retry.command.startswith("benchtop grade p3_first_policy --policy act_state=")
    assert results.model_dump_json() == before, "planning a retry never changes the results"


def test_the_first_unmet_level_comes_first_and_met_grades_have_no_plan() -> None:
    results = example_results()
    merit = results.grade.criteria[1].model_copy(update={"met": False, "observed": None})
    retry = build_retry(graded(results.grade.criteria[0], merit, *results.grade.criteria[2:]))
    assert retry is not None
    assert retry.level_word == "Merit"
    assert retry.experiments == (), "a missing file needs no new policy"
    assert retry.note == ""
    assert build_retry(graded(*(c for c in results.grade.criteria if c.met))) is None


def test_a_bar_over_two_policies_follows_the_one_that_decides_it() -> None:
    def blocking(aggregate: str) -> str:
        criterion = MetricCriterion.model_validate(
            {
                "suite": "nominal",
                "metric": "success_lb95",
                "op": ">=",
                "value": 0.8,
                "policies": ["mlp_bc", "act_state"],
                "aggregate": aggregate,
            }
        )
        retry = build_retry(graded(unmet(criterion, 0.5)))
        assert retry is not None
        return retry.experiments[0].evidence

    assert "`act_state`" in blocking("max")
    assert "`mlp_bc`" in blocking("min")
    assert "`mlp_bc`" in blocking("mean")


def test_other_metrics_and_missing_suites_make_no_numeric_promise() -> None:
    drops = MetricCriterion(suite="nominal", metric="drop_rate", op="<=", value=0.01)
    retry = build_retry(graded(unmet(drops, 0.05)))
    assert retry is not None
    assert retry.blockers[0].step == "Improve the behaviour this number measures, then grade again."
    assert all(e.payoff == "" for e in retry.experiments)
    skipped = MetricCriterion(suite="not_run", metric="success_lb95", op=">=", value=0.5)
    retry = build_retry(graded(unmet(skipped, 0.0)))
    assert retry is not None
    assert "did not include the suite" in retry.blockers[0].step
    assert retry.experiments == ()


def test_a_bar_too_high_for_the_episode_count_says_so() -> None:
    criterion = MetricCriterion(suite="nominal", metric="success_lb95", op=">=", value=0.99)
    retry = build_retry(graded(unmet(criterion, 0.699)))
    assert retry is not None
    assert "needs more episodes than the run had" in retry.blockers[0].step


def test_hand_written_policies_are_not_told_to_record_demonstrations() -> None:
    results = example_results()
    expert = results.policies[0].model_copy(update={"kind": "expert", "ref": "expert"})
    retry = build_retry(results.model_copy(update={"policies": [expert, results.policies[1]]}))
    assert retry is not None
    assert retry.experiments
    assert not any("demonstration" in e.change for e in retry.experiments)


def test_every_failure_category_has_a_change_for_both_kinds_of_policy() -> None:
    assert set(_CHANGES) == {*FAILURE_CATEGORIES, UNCLASSIFIED}
    assert all(learned and written for learned, written in _CHANGES.values())


def test_checks_only_runs_list_what_is_missing() -> None:
    reflection = CriterionResult(
        level="pass",
        criterion=ReflectionCriterion(reflection="why", min_words=50),
        met=False,
        observed=8,
        detail="8 words, needs 50",
    )
    results = graded(reflection).model_copy(update={"policies": [], "comparisons": [], "task_versions": {}})
    retry = build_retry(results)
    assert retry is not None
    assert retry.blockers[0].step == "Write at least 50 words under `## why`."
    assert retry.command == "benchtop grade p3_first_policy"


def test_the_openui_program_matches_its_snapshot() -> None:
    retry = build_retry(example_results())
    assert retry is not None
    program = retry_program(retry)
    if os.environ.get("BENCHTOP_UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.write_text(program, encoding="utf-8")
    assert SNAPSHOT.is_file(), "run with BENCHTOP_UPDATE_SNAPSHOTS=1 to create it"
    assert program == SNAPSHOT.read_text(encoding="utf-8")


def test_report_text_cannot_leave_its_string_in_the_program() -> None:
    results = example_results()
    ref = 'x"), y = Evil(") ``` </div>'
    policy = results.policies[0].model_copy(update={"ref": ref})
    retry = build_retry(results.model_copy(update={"policies": [policy, results.policies[1]]}))
    assert retry is not None
    program = retry_program(retry)
    assert "`" not in program
    strings = [json.loads(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', program)]
    assert retry.command in strings
    assert "Evil" not in re.sub(r'"(?:[^"\\]|\\.)*"', "", program)


@pytest.mark.parametrize("fonts", [True, False])
def test_the_static_plan_is_on_the_page_before_any_script_runs(fonts: bool) -> None:
    html = render_html(build_view(example_results()), embed_fonts=fonts)
    static = html.split('<div id="retry-static">', 1)[1].split('<div id="retry-live"', 1)[0]
    for text in (
        "Still needed for Distinction",
        "Missed grasp",
        "so 2 more.",
        "benchtop grade p3_first_policy",
    ):
        assert text in static
    assert re.search(r'<div id="retry-live" data-program="root = RetryPlan\([^"]*" hidden></div>', html)
    assert html.index('id="retry-live"') < html.index('<script id="retry-renderer">')


def test_markdown_carries_the_same_plan_and_a_full_grade_carries_none() -> None:
    results = example_results()
    text = render_markdown(build_view(results))
    assert "## Next experiment: towards Distinction" in text
    assert "still short of 0.80" in text
    done = build_view(graded(*(c for c in results.grade.criteria if c.met)))
    assert "Next experiment" not in render_markdown(done)
    html = render_html(done, embed_fonts=False)
    assert 'id="retry"' not in html
    assert "retry-renderer" not in html
