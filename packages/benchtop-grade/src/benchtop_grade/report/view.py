# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The report card's content, computed once from `results.json` for both the Markdown and HTML renderers.

[build_view][benchtop_grade.report.view.build_view] turns a validated
[Results][benchtop_grade.models.Results] (plus, when available, the rubric it was graded against and the
learner's reflection answers) into plain dataclasses: the headline, the criteria, one row per policy and
suite, stage funnels, the failure taxonomy, robustness against the unperturbed suite, comparisons, the
failure gallery and the commands that reproduce the run. Every interval is recomputed from counts with
`benchtop_core.stats`, never trusted from a stored field (ADR-017).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.stats import newcombe_interval, wilson_interval
from benchtop_grade.confusion import confusion_matrix
from benchtop_grade.models import ArtifactCriterion, CheckCriterion, MetricCriterion, ReflectionCriterion
from benchtop_grade.report._format import criterion_text, episodes_for_half_width, interval, number
from benchtop_grade.report._retry import build_retry
from benchtop_grade.report._sections import (
    UNCLASSIFIED,
    category_info,
    gallery_items,
    reflection_views,
    reproduction_commands,
    threshold_note,
)
from benchtop_grade.report.content import (
    ComparisonRow,
    ConfusionView,
    CriterionRow,
    FunnelSeries,
    FunnelView,
    PolicyView,
    ReportView,
    RobustnessRow,
    Stat,
    SuiteRow,
    TaxonomyCount,
    TaxonomyRow,
)
from benchtop_grade.taxonomy import CATEGORY_INFO

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_grade.models import PolicyRecord, Results, Rubric, SuiteResult

__all__ = ["GRADE_WORDS", "MAX_GALLERY", "build_view"]

GRADE_WORDS: Final = {"fail": "Fail", "pass": "Pass", "merit": "Merit", "distinction": "Distinction"}
GRADE_GLYPHS: Final = {"fail": "\N{MULTIPLICATION X}", "pass": "\N{CHECK MARK}", "merit": "\N{CHECK MARK}"}
LEVEL_WORDS: Final = {"pass": "Pass", "merit": "Merit", "distinction": "Distinction"}
MAX_GALLERY: Final = 24
"""Failed episodes shown in the gallery; the rest are counted, and listed in `results.json`."""
_KIND_WORDS: Final = {
    "lerobot_checkpoint": "LeRobot checkpoint",
    "callable": "Python callable",
    "expert": "Scripted expert",
    "replay": "Recorded actions",
}


def _suite_row(policy: PolicyRecord, index: int, suite: SuiteResult) -> SuiteRow:
    bounds = wilson_interval(suite.successes, suite.n)
    rate = suite.successes / suite.n
    return SuiteRow(
        policy=policy.id,
        index=index,
        suite_id=suite.suite_id,
        task=suite.task,
        split=suite.split,
        region=suite.region,
        perturbation=suite.perturbation.label() if suite.perturbation else None,
        n=suite.n,
        successes=suite.successes,
        rate=rate,
        low=bounds.low,
        high=bounds.high,
        to_target=episodes_for_half_width(rate, suite.n),
        instructions=suite.instructions,
    )


def _config(policy: PolicyRecord) -> tuple[tuple[str, str], ...]:
    rows = []
    for key, value in policy.config_summary.items():
        if isinstance(value, list):
            text = ", ".join(str(item) for item in value)
        elif isinstance(value, dict):
            text = ", ".join(f"{k}={v}" for k, v in value.items())
        else:
            text = str(value)
        rows.append((key, text))
    return tuple(rows)


def _funnels(results: Results) -> tuple[FunnelView, ...]:
    views = []
    for suite in results.primary_suites:
        stages = tuple(entry.stage for entry in suite.stage_funnel)
        if not stages:
            continue
        series = []
        for index, policy in enumerate(results.policies):
            other = policy.suite(suite.suite_id)
            if other is None:
                continue
            counts = {entry.stage: entry.entered for entry in other.stage_funnel}
            series.append(
                FunnelSeries(policy.id, index, other.n, tuple(counts.get(stage, 0) for stage in stages))
            )
        views.append(FunnelView(suite.suite_id, stages, tuple(series)))
    return tuple(views)


def _taxonomy(results: Results) -> tuple[TaxonomyRow, ...]:
    tallies: list[Counter[str]] = []
    for policy in results.policies:
        tally: Counter[str] = Counter()
        for suite in policy.suites:
            for episode in suite.episodes:
                if not episode.success:
                    tally[episode.failure_category or UNCLASSIFIED] += 1
        tallies.append(tally)
    order = [*CATEGORY_INFO, UNCLASSIFIED]
    present = [key for key in order if any(tally[key] for tally in tallies)]
    present.sort(key=lambda key: (-tallies[0][key], order.index(key)))
    rows = []
    for key in present:
        counts = []
        for index, (policy, tally) in enumerate(zip(results.policies, tallies, strict=True)):
            failures = sum(tally.values())
            bounds = wilson_interval(tally[key], failures) if failures else None
            counts.append(
                TaxonomyCount(
                    policy.id,
                    index,
                    tally[key],
                    failures,
                    bounds.low if bounds else 0.0,
                    bounds.high if bounds else 0.0,
                )
            )
        info = category_info(key)
        rows.append(
            TaxonomyRow(
                key=key,
                title=info.title if info else "Unclassified",
                summary=info.summary
                if info
                else "The episode failed in a way no rule matched (or the policy raised).",
                docs_path=info.docs_path if info else None,
                counts=tuple(counts),
            )
        )
    return tuple(rows)


def _robustness(results: Results) -> tuple[RobustnessRow, ...]:
    rows = []
    for index, policy in enumerate(results.policies):
        baselines = {
            (suite.task, suite.split, suite.region): suite
            for suite in reversed(policy.suites)
            if suite.perturbation is None and not _held_out(suite)
        }
        for suite in policy.suites:
            base = baselines.get((suite.task, suite.split, suite.region))
            if (suite.perturbation is None and not _held_out(suite)) or base is None:
                continue
            bounds = newcombe_interval(suite.successes, suite.n, base.successes, base.n)
            rate, base_rate = suite.successes / suite.n, base.successes / base.n
            rows.append(
                RobustnessRow(
                    policy=policy.id,
                    index=index,
                    suite_id=suite.suite_id,
                    label=_change_label(suite),
                    baseline=base.suite_id,
                    rate=rate,
                    baseline_rate=base_rate,
                    diff=rate - base_rate,
                    low=bounds.low,
                    high=bounds.high,
                    held_out=_held_out(suite),
                )
            )
    return tuple(rows)


def _held_out(suite: SuiteResult) -> bool:
    return suite.instructions == "held_out"


def _change_label(suite: SuiteResult) -> str:
    """What makes a suite differ from its baseline, e.g. `lighting · severity 2` or `held-out wording`."""
    parts = []
    if suite.perturbation is not None:
        parts.append(_perturbation_label(suite.perturbation.family, suite.perturbation.severity))
    if _held_out(suite):
        parts.append("held-out wording")
    return " · ".join(parts)


def _confusion(results: Results) -> tuple[ConfusionView, ...]:
    views = []
    for index, policy in enumerate(results.policies):
        for suite in policy.suites:
            matrix = confusion_matrix(suite.episodes)
            if matrix is not None:
                views.append(ConfusionView(policy.id, index, suite.suite_id, _held_out(suite), matrix))
    return tuple(views)


def _perturbation_label(family: str, severity: int) -> str:
    return f"{family.replace('_', ' ')} · severity {severity}"


def _comparisons(results: Results) -> tuple[ComparisonRow, ...]:
    rows = []
    for comparison in results.comparisons:
        a, b = results.policy(comparison.policy_a), results.policy(comparison.policy_b)
        suite_a = a.suite(comparison.suite_id) if a else None
        suite_b = b.suite(comparison.suite_id) if b else None
        if suite_a is None or suite_b is None:  # pragma: no cover (Results validation guarantees both)
            continue
        bounds = newcombe_interval(suite_a.successes, suite_a.n, suite_b.successes, suite_b.n)
        rate_a, rate_b = suite_a.successes / suite_a.n, suite_b.successes / suite_b.n
        rows.append(
            ComparisonRow(
                comparison.suite_id,
                comparison.policy_a,
                comparison.policy_b,
                rate_a,
                rate_b,
                rate_a - rate_b,
                bounds.low,
                bounds.high,
            )
        )
    return tuple(rows)


def _thresholds(criterion: object, default_policy: str) -> tuple[tuple[str, float, str], ...]:
    """`(suite, value, policy)` for a lower-bound threshold on one suite, which the success chart draws.

    One per policy the criterion measures: the better (`max`) or the worse (`min`) of several policies is
    compared against the same line, so it is drawn on each of their rows; their mean is not.
    """
    if not (
        isinstance(criterion, MetricCriterion)
        and criterion.metric == "success_lb95"
        and criterion.suite is not None
        and criterion.group_by is None
        and criterion.op in {">=", ">"}
    ):
        return ()
    if criterion.policies is None:
        return ((criterion.suite, criterion.value, criterion.policy or default_policy),)
    if criterion.aggregate == "mean":
        return ()
    return tuple((criterion.suite, criterion.value, policy) for policy in criterion.policies)


def _stats(results: Results, headline: SuiteRow | None, failures: int) -> tuple[Stat, ...]:
    episodes = sum(suite.n for policy in results.policies for suite in policy.suites)
    stats = []
    if headline is not None:
        stats.append(
            Stat(
                f"Success · {headline.suite_id}",
                number(headline.rate),
                f"95% interval {interval(headline.low, headline.high)}",
            )
        )
        stats.append(Stat("Lower bound", number(headline.low), "what thresholds are checked against"))
    met = sum(result.met for result in results.grade.criteria)
    stats.append(
        Stat("Criteria met", f"{met} of {len(results.grade.criteria)}", "Pass, Merit and Distinction")
    )
    if results.checks_only:
        return (*stats, *_hand_in_stats(results))
    suites = len(results.policies[0].suites)
    stats.append(
        Stat(
            "Episodes",
            f"{episodes:,}",
            f"{suites} suite{'s' * (suites != 1)} × {len(results.policies)} "
            f"polic{'ies' if len(results.policies) != 1 else 'y'}",
        )
    )
    stats.append(Stat("Failures", f"{failures:,}", "classified below, with videos when filmed"))
    return tuple(stats)


def _hand_in_stats(results: Results) -> tuple[Stat, ...]:
    """The checks-only headline numbers: how many criteria on checks, files and reflections were met.

    They count criteria, not distinct checks: a check graded at two levels (P0's quiz at Pass and at
    Distinction) is two criteria, as in the table below.
    """
    kinds = (
        ("Checks", CheckCriterion, "criteria met on numbers measured from the files"),
        ("Files", ArtifactCriterion, "criteria met: present and usable"),
        ("Reflections", ReflectionCriterion, "criteria met: long enough"),
    )
    stats = []
    for label, kind, note in kinds:
        results_of_kind = [result for result in results.grade.criteria if isinstance(result.criterion, kind)]
        if results_of_kind:
            met = sum(result.met for result in results_of_kind)
            stats.append(Stat(label, f"{met} of {len(results_of_kind)}", note))
    return tuple(stats)


def build_view(
    results: Results,
    *,
    rubric: Rubric | None = None,
    reflections: Mapping[str, str] | None = None,
    run_dir: Path | None = None,
    report_dir: Path | None = None,
    results_path: str = "results.json",
    gallery_limit: int = MAX_GALLERY,
) -> ReportView:
    """Compute a report card's content from a grading run.

    Args:
        results: The validated results.
        rubric: The rubric the run was graded against, for its title, reflection prompts and suite counts.
            Pass it only when its SHA-256 matches `results.rubric_sha256` (`write_reports` checks).
        reflections: The learner's answers (`benchtop_grade.submission.parse_reflections`), if found.
        run_dir: The run folder that holds the episode videos, if they are available.
        report_dir: Where the report is written; media paths are made relative to it. Defaults to `run_dir`.
        results_path: How the commands refer to `results.json`.
        gallery_limit: Most failed episodes to show in the gallery.

    Returns:
        The report's content.
    """
    rows = tuple(
        _suite_row(policy, index, suite)
        for index, policy in enumerate(results.policies)
        for suite in policy.suites
    )
    headline = rows[0] if rows else None
    report_dir = report_dir or run_dir or Path()
    gallery, failures = gallery_items(results, run_dir, report_dir, gallery_limit)
    answers, reflections_note = reflection_views(rubric, reflections)
    level = results.grade.level
    fingerprint = results.fingerprint
    packages = ", ".join(f"{name} {version}" for name, version in sorted(fingerprint.packages.items()))
    gpu = fingerprint.gpu or "none"
    environment = (
        ("OS", f"{fingerprint.os} {fingerprint.os_release} ({fingerprint.machine})"),
        ("Python", f"{fingerprint.python_implementation} {fingerprint.python}"),
        (
            "CPU",
            f"{fingerprint.cpu} · {fingerprint.cpu_count} logical · "
            f"{fingerprint.ram_gb:g}\N{NO-BREAK SPACE}GB RAM",
        ),
        ("Device", f"{fingerprint.torch_device or 'cpu'} · GPU {gpu}"),
        ("Rendering", fingerprint.mujoco_gl or "default"),
        ("Packages", packages or "not recorded"),
        ("Git commit", fingerprint.git_commit or "not recorded"),
    )
    run_spec: tuple[tuple[str, str], ...] = (
        ("Project", results.project),
        ("Run", "official" if results.official else "practice (not official)"),
        ("Finished", results.created_at_utc.strftime("%Y-%m-%d %H:%M UTC")),
        ("Benchtop", f"benchtop-grade {results.benchtop_version} · benchtop-sim {results.sim_version}"),
    )
    if results.checks_only:
        run_spec += (("Graded", "the hand-in only: no policy, no exam episodes"),)
    else:
        tasks = ", ".join(f"{task} v{version}" for task, version in sorted(results.task_versions.items()))
        run_spec += (
            ("Tasks", tasks),
            ("Exam salt", results.exam_salt),
            ("Seed list", f"sha256 {results.seed_list_sha256}"),
        )
    run_spec += (("Rubric", f"sha256 {results.rubric_sha256}"),)
    return ReportView(
        title=rubric.title if rubric else results.project,
        project=results.project,
        checks_only=results.checks_only,
        official=results.official,
        level=level,
        level_word=GRADE_WORDS[level],
        glyph=GRADE_GLYPHS.get(level, "\N{CHECK MARK}"),
        created=results.created_at_utc.strftime("%Y-%m-%d"),
        headline=headline,
        stats=_stats(results, headline, failures),
        policies=tuple(
            PolicyView(
                policy.id,
                index,
                _KIND_WORDS[policy.kind],
                policy.ref,
                policy.checkpoint_sha256,
                _config(policy),
            )
            for index, policy in enumerate(results.policies)
        ),
        suites=rows,
        criteria=tuple(
            CriterionRow(
                result.level,
                LEVEL_WORDS[result.level],
                result.met,
                criterion_text(result.criterion),
                result.detail,
                _thresholds(result.criterion, results.policies[0].id) if results.policies else (),
            )
            for result in results.grade.criteria
        ),
        comparisons=_comparisons(results),
        robustness=_robustness(results),
        confusion=_confusion(results),
        retry=build_retry(results),
        funnels=_funnels(results),
        taxonomy=_taxonomy(results),
        gallery=gallery,
        failures=failures,
        reflections=answers,
        reflections_note=reflections_note,
        commands=reproduction_commands(results, rubric, results_path),
        run_spec=run_spec,
        environment=environment,
        notes=(),
        threshold_note=threshold_note(results, rows),
        generator=f"benchtop-grade {results.benchtop_version}",
    )
