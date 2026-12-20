# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""From a grade to the next attempt: what blocks the next level and which one change to test (ADR-075).

Everything is read from the finished [Results][benchtop_grade.models.Results]: nothing here scores, re-scores
or guesses a number. [build_retry][benchtop_grade.report._retry.build_retry] picks the unmet criteria of the
next level and ranks the failure categories behind them; the suggested changes are reviewed text, the short
form of the docs page `concepts/failure-taxonomy`.
[retry_program][benchtop_grade.report._retry.retry_program] writes the same content as an OpenUI Lang program
for the report's bundled renderer (`tools/report-ui`).
"""

from __future__ import annotations

import json
import shlex
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Final

from benchtop_core.stats import wilson_interval
from benchtop_grade.models import CheckCriterion, MetricCriterion, ReflectionCriterion, compare
from benchtop_grade.report._format import criterion_text, number
from benchtop_grade.report._sections import UNCLASSIFIED, UNCLASSIFIED_SUMMARY, category_info, grade_command
from benchtop_grade.report.content import RetryBlocker, RetryExperiment, RetryView
from benchtop_grade.taxonomy import CATEGORY_INFO

if TYPE_CHECKING:
    from benchtop_grade.models import CriterionResult, EpisodeRecord, PolicyRecord, Results, SuiteResult

__all__ = ["MAX_EXPERIMENTS", "build_retry", "retry_program"]

MAX_EXPERIMENTS: Final = 4
"""Failure categories offered as experiments, most frequent first."""
_WATCH: Final = 3
_LEVELS: Final = (("pass", "Pass"), ("merit", "Merit"), ("distinction", "Distinction"))

_CHANGES: Final[dict[str, tuple[str, str]]] = {
    "never_reached": (
        "Add demonstrations whose start positions cover the part of the workspace where these episodes "
        "began.",
        "Check the target your code computes for these seeds against the object's true position.",
    ),
    "missed_grasp": (
        "Add demonstrations of the final approach, slowed down near the object.",
        "Lower the grasp height or close the gripper later; change only one of the two.",
    ),
    "dropped_in_transport": (
        "Add demonstrations that grip firmly and carry slowly.",
        "Close the gripper further before lifting, and keep that command during the carry.",
    ),
    "misplaced": (
        "Add demonstrations that pause above the goal before releasing.",
        "Wait until the arm has settled above the goal before you open the gripper.",
    ),
    "not_released": (
        "Add demonstrations that open the gripper fully and hold it open for a moment.",
        "Command the gripper fully open at the goal and hold it there for a few steps.",
    ),
    "wrong_object": (
        "Balance the demonstrations across the instructions, so every colour is named equally often.",
        "Check how your code turns the instruction into the object it picks.",
    ),
    "collision": (
        "Add demonstrations that pass the obstacle with more clearance.",
        "Move the waypoints beside the obstacle further away from it.",
    ),
    "timeout_hesitation": (
        "Check the policy's inputs and normalisation at the step where the arm stops; a constant action "
        "often means a constant input.",
        "Print your code's state at the step where the arm stops, and fix the condition it waits for.",
    ),
    "jitter": (
        "Play longer action chunks, or smooth where one chunk hands over to the next.",
        "Limit how far the joint targets may move in one step.",
    ),
    "unstable_grasp": (
        "Add demonstrations that centre the jaws on the object and close firmly.",
        "Centre the jaws on the object before closing, and close further.",
    ),
    UNCLASSIFIED: (
        "Read the run's log for these seeds first: the policy may have raised an error.",
        "Read the run's log for these seeds first: your code may have raised an error.",
    ),
}
"""Category → the change to test for a trained policy and for hand-written code."""
_HAND_WRITTEN: Final = frozenset({"callable", "expert"})


def _measured(results: Results, criterion: MetricCriterion) -> tuple[PolicyRecord, list[SuiteResult]] | None:
    """The policy that decides a metric criterion, with the suites it reads.

    Of several policies, `max` is decided by the better one; `min` and `mean` gain most from the worse one.
    """
    if not results.policies:
        return None
    runs = []
    for name in criterion.policies or [criterion.policy or results.policies[0].id]:
        policy = results.policy(name)
        if policy is None:
            continue
        suites = [suite for suite in policy.suites if suite.suite_id in criterion.suite_ids]
        if suites:
            runs.append((policy, suites))
    if not runs:
        return None
    pick = max if criterion.aggregate == "max" else min
    return pick(runs, key=lambda run: min(wilson_interval(s.successes, s.n).low for s in run[1]))


def _lower_bound_on_one_suite(criterion: MetricCriterion) -> bool:
    return (
        criterion.metric == "success_lb95"
        and criterion.suite is not None
        and criterion.group_by is None
        and criterion.aggregate != "mean"
        and not (criterion.aggregate == "min" and len(criterion.policies or []) > 1)
        and criterion.op in {">=", ">"}
    )


def _clears(successes: int, n: int, criterion: MetricCriterion) -> bool:
    return compare(wilson_interval(successes, n).low, criterion.op, criterion.value)


def _metric_step(results: Results, criterion: MetricCriterion) -> str:
    measured = _measured(results, criterion)
    if measured is None:
        return "This run did not include the suite the bar reads; grade the whole rubric."
    if not _lower_bound_on_one_suite(criterion):
        return "Improve the behaviour this number measures, then grade again."
    policy, (suite, *_) = measured
    needed = next((k for k in range(suite.n + 1) if _clears(k, suite.n, criterion)), None)
    if needed is None:
        return (
            f"Even {suite.n} of {suite.n} successes fall short: this bar needs more episodes than the run "
            "had."
        )
    return (
        f"Needs {needed} of {suite.n} successes on `{suite.suite_id}`; `{policy.id}` had {suite.successes}, "
        f"so {needed - suite.successes} more."
    )


def _blocker(results: Results, result: CriterionResult) -> RetryBlocker:
    criterion = result.criterion
    if isinstance(criterion, MetricCriterion):
        step = _metric_step(results, criterion)
    elif isinstance(criterion, ReflectionCriterion):
        step = f"Write at least {criterion.min_words:,} words under `## {criterion.reflection}`."
    elif isinstance(criterion, CheckCriterion):
        step = "Fix what this check measures in your files, then grade again."
    else:
        step = "Add this file where the rubric names it, then grade again."
    return RetryBlocker(criterion_text(criterion), result.detail or "not met", step)


def _payoff(criterion: MetricCriterion, suites: list[SuiteResult], count: int) -> str:
    """What the bar would read if every episode of one category succeeded: the ceiling of one change."""
    if not _lower_bound_on_one_suite(criterion):
        return ""
    (suite, *_) = suites
    successes = suite.successes + count
    verdict = "enough for" if _clears(successes, suite.n, criterion) else "still short of"
    low = wilson_interval(successes, suite.n).low
    return (
        f"If all {count} had succeeded, the run would have had {successes} of {suite.n}: a lower bound of "
        f"{number(low)}, {verdict} {number(criterion.value)}."
    )


def _experiments(results: Results, criterion: MetricCriterion) -> tuple[RetryExperiment, ...]:
    measured = _measured(results, criterion)
    if measured is None:
        return ()
    policy, suites = measured
    failed: defaultdict[str, list[tuple[str, EpisodeRecord]]] = defaultdict(list)
    for suite in suites:
        for episode in suite.episodes:
            if not episode.success:
                failed[episode.failure_category or UNCLASSIFIED].append((suite.suite_id, episode))
    failures = sum(len(items) for items in failed.values())
    episodes = sum(suite.n for suite in suites)
    successes = sum(suite.successes for suite in suites)
    where = ", ".join(f"`{suite.suite_id}`" for suite in suites)
    order = [*CATEGORY_INFO, UNCLASSIFIED]
    ranked = sorted(failed, key=lambda key: (-len(failed[key]), order.index(key)))
    experiments = []
    for key in ranked[:MAX_EXPERIMENTS]:
        items = failed[key]
        count = len(items)
        info = category_info(key)
        stages = Counter(episode.stage_reached for _, episode in items if episode.stage_reached)
        stage = f" Furthest stage, most often: `{stages.most_common(1)[0][0]}`." if stages else ""
        experiments.append(
            RetryExperiment(
                key=key,
                title=info.title if info else "Unclassified",
                count=count,
                failures=failures,
                evidence=(
                    f"{count} of {failures} failed episodes of `{policy.id}` on {where}. "
                    f"{info.summary if info else UNCLASSIFIED_SUMMARY}{stage}"
                ),
                payoff=_payoff(criterion, suites, count),
                change=_CHANGES[key][policy.kind in _HAND_WRITTEN],
                baseline=(
                    f"{count} of {episodes} episodes ended this way and {successes} of {episodes} succeeded. "
                    "Keep the change only if the first number falls and the second rises."
                ),
                seeds=", ".join(f"{suite_id} {episode.seed}" for suite_id, episode in items[:_WATCH]),
                docs_path=info.docs_path if info else "",
            )
        )
    return tuple(experiments)


def build_retry(results: Results) -> RetryView | None:
    """Say what blocks the next grade level and which changes to test for it.

    Args:
        results: The validated results; they are read, never changed.

    Returns:
        The plan, or `None` when every criterion is met.
    """
    unmet = [result for result in results.grade.criteria if not result.met]
    levels = {result.level for result in unmet}
    target = next(((level, word) for level, word in _LEVELS if level in levels), None)
    if target is None:
        return None
    next_level, level_word = target
    blocking = [result for result in unmet if result.level == next_level]
    experiments: tuple[RetryExperiment, ...] = ()
    for item in blocking:
        if isinstance(item.criterion, MetricCriterion):
            experiments = _experiments(results, item.criterion)
            if experiments:
                break
    note = ""
    if experiments:
        note = (
            "Change one thing, and try it on practice (validation) seeds first. Repeating the exam until it "
            "passes tunes the policy to the exam, and the grade stops meaning anything."
        )
    return RetryView(
        level_word=level_word,
        blockers=tuple(_blocker(results, result) for result in blocking),
        experiments=experiments,
        command=shlex.join(grade_command(results)),
        note=note,
    )


def _literal(value: str | int) -> str:
    """A value as an OpenUI Lang literal: JSON, with backticks escaped so text can never open a code fence."""
    return json.dumps(value, ensure_ascii=False).replace("`", "\\u0060")


def _call(component: str, *values: str | int) -> str:
    return f"{component}({', '.join(_literal(value) for value in values)})"


def retry_program(retry: RetryView) -> str:
    """Write the plan as an OpenUI Lang program: the root first, then its named children.

    The argument order is the prop order of the components in `tools/report-ui/src/library.jsx`.
    """
    blockers = [f"blocker{index}" for index in range(1, len(retry.blockers) + 1)]
    experiments = [f"experiment{index}" for index in range(1, len(retry.experiments) + 1)]
    lines = [
        f"root = RetryPlan({_literal(retry.level_word)}, [{', '.join(blockers)}], "
        f"[{', '.join(experiments)}], {_literal(retry.command)}, {_literal(retry.note)})"
    ]
    lines += [
        f"{name} = {_call('Blocker', b.requirement, b.measured, b.step)}"
        for name, b in zip(blockers, retry.blockers, strict=True)
    ]
    lines += [
        f"{name} = "
        + _call(
            "Experiment",
            e.key,
            e.title,
            e.count,
            e.failures,
            e.evidence,
            e.payoff,
            e.change,
            e.baseline,
            e.seeds,
            e.docs_path,
        )
        for name, e in zip(experiments, retry.experiments, strict=True)
    ]
    return "\n".join(lines) + "\n"
