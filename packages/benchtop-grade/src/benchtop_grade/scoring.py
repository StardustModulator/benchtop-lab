# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a rubric's criteria on suite results and hand-ins, and derive the grade (PLAN §7.2, §7.5).

Everything here is a pure function of its inputs: the rubric, each graded policy's suite results and what the
learner handed in besides the policies ([Submission][benchtop_grade.scoring.Submission]: artifacts found,
reflection answers and check values). `benchtop_grade.submission` reads those from a folder.

Success bounds are always recomputed from the counts with `benchtop_core.stats.wilson_interval`, never read
from the stored `lb95` / `ub95`, which `results.json` may hold rounded (ADR-017). Grade levels are cumulative:
Merit requires Pass and Distinction requires Merit (`benchtop_grade.models.achieved_level`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import fmean
from typing import TYPE_CHECKING, Final

from benchtop_core.compat import IMAGE_PREFIX
from benchtop_core.stats import newcombe_interval, wilson_interval
from benchtop_grade.confusion import OBJECTS
from benchtop_grade.models import (
    ArtifactCriterion,
    CheckCriterion,
    Comparison,
    ComparisonArtifact,
    Criterion,
    CriterionResult,
    Grade,
    GradeLevel,
    MetricCriterion,
    PolicyRecord,
    ReflectionCriterion,
    Rubric,
    SuiteResult,
    achieved_level,
    compare,
)
from benchtop_grade.models._common import RESULTS_CONFIDENCE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from benchtop_grade.models import EpisodeRecord

__all__ = [
    "ROUTE_GROUPS",
    "Submission",
    "compare_policies",
    "count_words",
    "evaluate_criterion",
    "evaluate_grade",
    "metric_value",
    "route_shares",
]

ROUTE_GROUPS: Final = ("left", "right")
"""The routes around the wall `route_share` measures: every successful path goes around one end (ADR-027)."""

_WORD: Final = re.compile(r"[^\W_]+(?:['\u2019-][^\W_]+)*")
_SYMBOLS: Final = {">=": "≥", ">": ">", "<=": "≤", "<": "<"}
_METRIC_WORDS: Final = {
    "success_lb95": "lower bound of the 95% interval of the success rate",
    "success_ub95": "upper bound of the 95% interval of the success rate",
    "success_rate": "success rate",
    "wrong_object_rate": "wrong-object rate",
    "collision_rate": "collision rate",
    "drop_rate": "drop rate",
    "route_share": "share of successes per route",
}
_AGGREGATES: Final[Mapping[str, Callable[[Sequence[float]], float]]] = {"mean": fmean, "min": min, "max": max}


@dataclass(frozen=True)
class Submission:
    """What the learner handed in besides the graded policies.

    Attributes:
        artifacts: Artifact id → `None` when the file is there and usable, otherwise one sentence saying what
            is wrong (missing, empty, wrong type). Comparison artifacts are judged from the results instead.
        reflections: Reflection id → the learner's answer.
        checks: Check id → its measured value.
        check_notes: Check id → where a project checker measured its value, or why it could not; a criterion
            on that check that is not met quotes it, so the learner sees the cause and not a bare number.
    """

    artifacts: Mapping[str, str | None] = field(default_factory=dict)
    reflections: Mapping[str, str] = field(default_factory=dict)
    checks: Mapping[str, float] = field(default_factory=dict)
    check_notes: Mapping[str, str] = field(default_factory=dict)


def count_words(text: str) -> int:
    """Count the words in an answer: runs of letters or digits, joined by an apostrophe or a hyphen.

    Markdown punctuation, list markers and bare symbols do not count, so `well-known` is one word and
    `- (see 3.2)` is three (`see`, `3`, `2`).

    Examples:
        >>> count_words("The policy's success fell by 12 points - see the plot.")
        10
    """
    return len(_WORD.findall(text))


def _fraction(count: int, n: int) -> float:
    return count / n


def metric_value(metric: str, episodes: Sequence[EpisodeRecord]) -> float | None:  # noqa: PLR0911
    """One metric of a set of episodes, or `None` when the episodes do not report it.

    Args:
        metric: A `SuiteMetric` other than `route_share` (see `route_shares`).
        episodes: The episodes, for example one suite or one instruction group of it.

    Returns:
        A fraction in [0, 1], or `None` for no episodes or a metric none of them reports.

    Raises:
        ValueError: If `metric` is not one of the episode metrics.
    """
    n = len(episodes)
    if n == 0:
        return None
    successes = sum(episode.success for episode in episodes)
    match metric:
        case "success_lb95":
            return wilson_interval(successes, n, confidence=RESULTS_CONFIDENCE).low
        case "success_ub95":
            return wilson_interval(successes, n, confidence=RESULTS_CONFIDENCE).high
        case "success_rate":
            return _fraction(successes, n)
        case "wrong_object_rate":
            flags = [episode.metrics.wrong_object for episode in episodes]
            return None if all(flag is None for flag in flags) else _fraction(sum(bool(f) for f in flags), n)
        case "collision_rate":
            counts = [episode.metrics.collisions_with_obstacle for episode in episodes]
            return None if all(c is None for c in counts) else _fraction(sum(bool(c) for c in counts), n)
        case "drop_rate":
            drops = [episode.metrics.drops for episode in episodes]
            return None if all(d is None for d in drops) else _fraction(sum(bool(d) for d in drops), n)
    msg = f"unknown episode metric {metric!r}"
    raise ValueError(msg)


def route_shares(episodes: Sequence[EpisodeRecord]) -> dict[str, float] | None:
    """Fraction of successful episodes that went around each end of the wall; `None` with no successes."""
    routes = [episode.metrics.route for episode in episodes if episode.success]
    if not routes:
        return None
    return {route: routes.count(route) / len(routes) for route in ROUTE_GROUPS}


def _groups(episodes: Sequence[EpisodeRecord], group_by: str) -> dict[str, list[EpisodeRecord]]:
    groups: dict[str, list[EpisodeRecord]] = {}
    for episode in episodes:
        match group_by:
            case "instruction":
                key = episode.instruction
            case "named_object":
                key = episode.named_object
            case _:
                key = episode.metrics.route
        groups.setdefault(key or "none", []).append(episode)
    if group_by == "named_object":  # scene order, as in the confusion matrix
        rank = {name: i for i, name in enumerate(OBJECTS)}
        return {key: groups[key] for key in sorted(groups, key=lambda k: (rank.get(k, len(OBJECTS)), k))}
    return dict(sorted(groups.items()))


@dataclass(frozen=True)
class _Measured:
    """The values a metric criterion combines, one per (suite, group), or why it could not be measured."""

    values: dict[str, float]
    problem: str | None = None


def _measure(criterion: MetricCriterion, suites: Sequence[SuiteResult]) -> _Measured:
    values: dict[str, float] = {}
    for suite in suites:
        if criterion.metric == "route_share":
            shares = route_shares(suite.episodes)
            if shares is None:
                return _Measured(values, f"`{suite.suite_id}` has no successful episode to take a route")
            values |= {f"{suite.suite_id}/{route}": share for route, share in shares.items()}
            continue
        if criterion.group_by == "named_object" and any(e.named_object is None for e in suite.episodes):
            # A results.json written before episodes recorded their named cube: one "none" group would
            # stand in for the four colours and `min` would quietly become the overall rate.
            return _Measured(
                values,
                f"`{suite.suite_id}` episodes do not record which cube was named (a results.json from "
                "before per-colour grouping); grade again with `benchtop grade`",
            )
        if criterion.group_by == "named_object":
            unnamed = [c for c in OBJECTS if not any(e.named_object == c for e in suite.episodes)]
            if unnamed:
                # "Every colour" cannot hold for a colour with no episode: it has no rate to check.
                return _Measured(
                    values,
                    f"no `{suite.suite_id}` episode named {', '.join(unnamed)}, so not every colour has a "
                    "rate; grade more episodes",
                )
        groups = (
            {suite.suite_id: list(suite.episodes)}
            if criterion.group_by is None
            else {
                f"{suite.suite_id}/{key}": group
                for key, group in _groups(suite.episodes, criterion.group_by).items()
            }
        )
        for label, episodes in groups.items():
            value = metric_value(criterion.metric, episodes)
            if value is None:
                return _Measured(values, f"`{suite.suite_id}` episodes do not report `{criterion.metric}`")
            values[label] = value
    return _Measured(values)


def _shown(observed: float, threshold: float) -> tuple[str, str]:
    """Format both numbers with two or more decimals, enough to tell a different value from the threshold.

    So a report never reads "0.60 not ≥ 0.60" (a Wilson bound such as 17/21's 0.5999944 needs five).

    Examples:
        >>> _shown(0.5999943530979508, 0.6)
        ('0.59999', '0.60000')
    """
    for decimals in range(2, 12):  # past 11 decimals a float's own digits run out; show it exactly
        left, right = f"{observed:.{decimals}f}", f"{threshold:.{decimals}f}"
        if left != right or observed == threshold:
            return left, right
    return repr(observed), repr(threshold)


def _counts(suites: Sequence[tuple[str, SuiteResult]]) -> str:
    return ", ".join(f"{label} {s.successes}/{s.n}" for label, s in suites)


def _evaluate_metric(
    level: GradeLevel, criterion: MetricCriterion, records: Mapping[str, PolicyRecord | None]
) -> CriterionResult:
    """Measure a metric criterion on one policy, or on each of several and combine them with `aggregate`."""

    def unmet(why: str) -> CriterionResult:
        return CriterionResult(level=level, criterion=criterion, met=False, detail=why)

    several = len(records) > 1
    values: dict[str, float] = {}
    counted: list[tuple[str, SuiteResult]] = []
    for policy, record in records.items():
        if record is None:
            return unmet(f"policy `{policy}` was not graded")
        suites: list[SuiteResult] = []
        for suite_id in criterion.suite_ids:
            found = record.suite(suite_id)
            if found is None:
                return unmet(f"suite `{suite_id}` was not run for policy `{policy}`")
            suites.append(found)
        measured = _measure(criterion, suites)
        if measured.problem is not None:
            return unmet(f"{measured.problem} (policy `{policy}`)" if several else measured.problem)
        prefix = f"{policy}/" if several else ""
        values |= {f"{prefix}{label}": value for label, value in measured.values.items()}
        counted += [(f"`{prefix}{suite.suite_id}`", suite) for suite in suites]
    observed = (
        next(iter(values.values()))
        if len(values) == 1
        else _AGGREGATES[criterion.aggregate or "mean"](list(values.values()))
    )
    met = compare(observed, criterion.op, criterion.value)
    what = _METRIC_WORDS[criterion.metric]
    if len(values) > 1:
        parts = ", ".join(f"{label} {value:.2f}" for label, value in values.items())
        units = [] if criterion.group_by is None else [f"groups by {criterion.group_by}"]
        if criterion.suites is not None and criterion.group_by is None:
            units.append("suites")
        if several:
            units.append("policies")
        what = f"{criterion.aggregate} {what} over {len(values)} {' × '.join(units)} ({parts})"
    shown, threshold = _shown(observed, criterion.value)
    symbol = _SYMBOLS[criterion.op] if met else f"not {_SYMBOLS[criterion.op]}"
    rule = f"{shown} {symbol} {threshold}"
    detail = f"{what}: {rule} ({_counts(counted)} successes)"
    return CriterionResult(level=level, criterion=criterion, met=met, observed=observed, detail=detail)


def _evaluate_comparison(
    level: GradeLevel,
    criterion: ArtifactCriterion,
    artifact: ComparisonArtifact,
    policies: Sequence[PolicyRecord],
) -> CriterionResult:
    by_id = {policy.id: policy for policy in policies}
    missing = [name for name in artifact.policies if name not in by_id]
    if missing:
        names = " and ".join(f"`{name}`" for name in missing)
        detail = f"the comparison needs {names} graded in the same run (--policy NAME=PATH)"
        return CriterionResult(level=level, criterion=criterion, met=False, detail=detail)
    a, b = (by_id[name] for name in artifact.policies)
    for suite_id in artifact.suites:
        suite_a, suite_b = a.suite(suite_id), b.suite(suite_id)
        if suite_a is None or suite_b is None:
            detail = f"suite `{suite_id}` was not run for both `{a.id}` and `{b.id}`"
            return CriterionResult(level=level, criterion=criterion, met=False, detail=detail)
        if suite_a.seeds != suite_b.seeds:
            detail = f"`{a.id}` and `{b.id}` ran different seeds on `{suite_id}`"
            return CriterionResult(level=level, criterion=criterion, met=False, detail=detail)
    problem = _same_checkpoint(a, b) or _ablation_problem(artifact, a, b)
    if problem:
        return CriterionResult(level=level, criterion=criterion, met=False, detail=problem)
    suites = ", ".join(f"`{suite_id}`" for suite_id in artifact.suites)
    detail = f"`{a.id}` and `{b.id}` compared on the same seeds of {suites}"
    if artifact.ablated_cameras:
        cameras = " and ".join(f"`{camera}`" for camera in artifact.ablated_cameras)
        detail += f"; `{b.id}` reads no {cameras} camera"
    return CriterionResult(level=level, criterion=criterion, met=True, detail=detail)


def _same_checkpoint(a: PolicyRecord, b: PolicyRecord) -> str | None:
    """Why two checkpoint policies cannot be compared, if they are one checkpoint (ADR-067)."""
    if a.checkpoint_sha256 is None or a.checkpoint_sha256 != b.checkpoint_sha256:
        return None
    return (
        f"`{a.id}` and `{b.id}` are the same checkpoint (weights {a.checkpoint_sha256[:12]}…): "
        "the comparison needs two separately trained policies"
    )


def _cameras_read(policy: PolicyRecord) -> set[str] | None:
    """The cameras a graded checkpoint was fed, or `None` when its record cannot tell.

    `cameras` (recorded since ADR-067) holds the environment's camera names after any rename map; older
    records only hold the checkpoint card's `inputs`, whose `observation.images.<camera>` names are then used.
    """
    summary = policy.config_summary
    for key, prefix in (("cameras", ""), ("inputs", IMAGE_PREFIX)):
        names = summary.get(key)
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            return {str(name).removeprefix(prefix) for name in names if str(name).startswith(prefix)}
    return None


def _ablation_problem(artifact: ComparisonArtifact, a: PolicyRecord, b: PolicyRecord) -> str | None:
    """Why the comparison is not the ablation the rubric asks for: `b` must lack each camera `a` reads."""
    if not artifact.ablated_cameras:
        return None
    seen: dict[str, set[str]] = {}
    for policy in (a, b):
        cameras = _cameras_read(policy)
        if cameras is None:
            names = " and ".join(f"`{camera}`" for camera in artifact.ablated_cameras)
            return (
                f"cannot tell which cameras `{policy.id}` reads (it declares no inputs), so the {names} "
                "ablation cannot be checked: grade a LeRobot checkpoint"
            )
        seen[policy.id] = cameras
    for camera in artifact.ablated_cameras:
        if camera in seen[b.id]:
            return (
                f"`{b.id}` reads the `{camera}` camera, but this comparison removes it: "
                f"train `{b.id}` on a dataset without {IMAGE_PREFIX}{camera}"
            )
        if camera not in seen[a.id]:
            return f"`{a.id}` does not read the `{camera}` camera, so there is nothing to ablate"
    return None


def evaluate_criterion(
    level: GradeLevel,
    criterion: Criterion,
    rubric: Rubric,
    policies: Sequence[PolicyRecord],
    submission: Submission,
) -> CriterionResult:
    """Decide whether one criterion is met, with the observed value and one sentence for the report.

    A criterion that cannot be measured (a suite that was not run, a missing file or answer) is not met, and
    its detail says why. Nothing here raises for a learner's mistake.

    Args:
        level: The grade level the criterion belongs to.
        criterion: The criterion, as written in the rubric.
        rubric: The rubric it comes from (artifact, reflection and check definitions).
        policies: Every graded policy and its suite results.
        submission: Artifacts, reflection answers and check values the learner handed in.

    Returns:
        The criterion's result.
    """
    if isinstance(criterion, MetricCriterion):
        names = criterion.policies or [criterion.policy or rubric.primary_policy]
        by_id = {policy.id: policy for policy in policies}
        return _evaluate_metric(level, criterion, {name: by_id.get(name) for name in names})
    if isinstance(criterion, ArtifactCriterion):
        spec = next(artifact for artifact in rubric.artifacts if artifact.id == criterion.artifact)
        if isinstance(spec, ComparisonArtifact):
            return _evaluate_comparison(level, criterion, spec, policies)
        if criterion.artifact not in submission.artifacts:
            problem: str | None = f"`{spec.path}` was not checked"
        else:
            problem = submission.artifacts[criterion.artifact]
        detail = problem if problem is not None else f"found `{spec.path}`"
        return CriterionResult(level=level, criterion=criterion, met=problem is None, detail=detail)
    if isinstance(criterion, ReflectionCriterion):
        answer = submission.reflections.get(criterion.reflection)
        if answer is None or not answer.strip():
            section = f"`## {criterion.reflection}`"
            detail = f"no answer to `{criterion.reflection}` (a {section} section in reflections.md)"
            return CriterionResult(level=level, criterion=criterion, met=False, detail=detail)
        words = count_words(answer)
        met = words >= criterion.min_words
        sign = "≥" if met else "<"
        detail = f"{words} words {sign} {criterion.min_words}"
        return CriterionResult(
            level=level, criterion=criterion, met=met, observed=float(words), detail=detail
        )
    return _evaluate_check(level, criterion, rubric, submission)


def _evaluate_check(
    level: GradeLevel, criterion: CheckCriterion, rubric: Rubric, submission: Submission
) -> CriterionResult:
    value = submission.checks.get(criterion.check)
    note = submission.check_notes.get(criterion.check)
    if value is None:
        detail = f"not measured: {note}" if note else f"no value for `{criterion.check}` in checks.json"
        return CriterionResult(level=level, criterion=criterion, met=False, detail=detail)
    spec = next(check for check in rubric.checks if check.id == criterion.check)
    gap = "" if (spec.unit or "").startswith("/") else "\N{NO-BREAK SPACE}"  # "97/100", but "100 %"
    unit = f"{gap}{spec.unit}" if spec.unit else ""
    met = compare(value, criterion.op, criterion.value)
    symbol = _SYMBOLS[criterion.op] if met else f"not {_SYMBOLS[criterion.op]}"
    detail = f"{value:g}{unit} {symbol} {criterion.value:g}{unit}"
    if note and not met:
        detail = f"{detail}: {note}"
    return CriterionResult(level=level, criterion=criterion, met=met, observed=value, detail=detail)


def compare_policies(rubric: Rubric, policies: Sequence[PolicyRecord]) -> list[Comparison]:
    """Compare every pair of graded policies on every suite both ran on the same seeds (PLAN §7.5).

    Pairs follow the order of `policies` (the primary policy first), suites the rubric's order. The
    difference is A minus B with its 95% Newcombe interval; the policies differ only if it excludes zero.

    Args:
        rubric: The rubric, for the suite order.
        policies: The graded policies.

    Returns:
        One comparison per pair and shared suite; empty with fewer than two policies.
    """
    comparisons: list[Comparison] = []
    for i, a in enumerate(policies):
        for b in policies[i + 1 :]:
            for suite in rubric.suites:
                suite_a, suite_b = a.suite(suite.id), b.suite(suite.id)
                if suite_a is None or suite_b is None or suite_a.seeds != suite_b.seeds:
                    continue
                interval = newcombe_interval(
                    suite_a.successes, suite_a.n, suite_b.successes, suite_b.n, confidence=RESULTS_CONFIDENCE
                )
                rate_a, rate_b = suite_a.successes / suite_a.n, suite_b.successes / suite_b.n
                comparisons.append(
                    Comparison(
                        suite_id=suite.id,
                        policy_a=a.id,
                        policy_b=b.id,
                        rate_a=rate_a,
                        rate_b=rate_b,
                        diff=rate_a - rate_b,
                        diff_lb95=interval.low,
                        diff_ub95=interval.high,
                    )
                )
    return comparisons


def evaluate_grade(rubric: Rubric, policies: Sequence[PolicyRecord], submission: Submission) -> Grade:
    """Evaluate every criterion of the rubric, Pass first, and derive the cumulative grade.

    Args:
        rubric: The rubric.
        policies: Every graded policy and its suite results.
        submission: What the learner handed in besides the policies.

    Returns:
        The grade: `fail`, `pass`, `merit` or `distinction`, with one result per criterion.
    """
    results = [
        evaluate_criterion(level, criterion, rubric, policies, submission)
        for level, criterion in rubric.grades.by_level()
    ]
    return Grade(level=achieved_level(results), criteria=results)
