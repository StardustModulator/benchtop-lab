# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The report card's content as plain, frozen dataclasses, filled by `benchtop_grade.report.view.build_view`.

The Markdown and HTML renderers read only these, so both show the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_grade.report._format import TARGET_HALF_WIDTH, number

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.confusion import ConfusionMatrix

__all__ = [
    "CHECKS_ONLY_NOTE",
    "ComparisonRow",
    "ConfusionView",
    "CriterionRow",
    "FunnelSeries",
    "FunnelView",
    "GalleryItem",
    "PolicyView",
    "ReflectionView",
    "ReportView",
    "RetryBlocker",
    "RetryExperiment",
    "RetryView",
    "RobustnessRow",
    "Stat",
    "SuiteRow",
    "TaxonomyCount",
    "TaxonomyRow",
    "target_text",
]


CHECKS_ONLY_NOTE: Final = (
    "This project grades no policy, so nothing was run: every criterion below is a number measured from "
    "the files you handed in, a file that has to be there, or a reflection you wrote."
)
"""The note a checks-only report card (ADR-052) opens with."""


@dataclass(frozen=True)
class Stat:
    """One number in the summary row: a label, the value and a short note under it."""

    label: str
    value: str
    note: str


@dataclass(frozen=True)
class PolicyView:
    """A graded policy: name, series index (colour and marker), how it was loaded and its configuration."""

    id: str
    index: int
    kind: str
    ref: str
    checkpoint_sha256: str | None
    config: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SuiteRow:
    """One policy on one suite: counts, the recomputed Wilson interval and how to narrow it.

    Attributes:
        to_target: Episodes that would bring the interval to ±`TARGET_HALF_WIDTH` at the same rate (`n` when
            it already is; `None` when more than 10 000 would be needed).
        instructions: `sort` only: `held_out` when the suite used the paraphrased instructions.
    """

    policy: str
    index: int
    suite_id: str
    task: str
    split: str
    region: str
    perturbation: str | None
    n: int
    successes: int
    rate: float
    low: float
    high: float
    to_target: int | None
    instructions: str | None = None

    @property
    def half_width(self) -> float:
        """Half the interval's width."""
        return (self.high - self.low) / 2

    @property
    def failures(self) -> int:
        """Failed episodes."""
        return self.n - self.successes


@dataclass(frozen=True)
class FunnelSeries:
    """How many of one policy's episodes entered each stage of a suite."""

    policy: str
    index: int
    n: int
    entered: tuple[int, ...]


@dataclass(frozen=True)
class FunnelView:
    """The stage funnel of one suite, one series per policy."""

    suite_id: str
    stages: tuple[str, ...]
    series: tuple[FunnelSeries, ...]


@dataclass(frozen=True)
class TaxonomyCount:
    """One policy's failures in one category, as a share of its failures with a Wilson interval."""

    policy: str
    index: int
    count: int
    failures: int
    low: float
    high: float

    @property
    def share(self) -> float:
        """The fraction of the policy's failures in this category."""
        return self.count / self.failures if self.failures else 0.0


@dataclass(frozen=True)
class TaxonomyRow:
    """A failure category with each policy's count; `key` is `unclassified` for failures with no category."""

    key: str
    title: str
    summary: str
    docs_path: str | None
    counts: tuple[TaxonomyCount, ...]


@dataclass(frozen=True)
class ConfusionView:
    """One policy's per-instruction confusion matrix on one `sort` suite (`benchtop_grade.confusion`).

    Attributes:
        policy: The policy's id.
        index: The policy's position in the run.
        suite_id: The suite.
        held_out: Whether the suite used the held-out paraphrases.
        matrix: The counts.
    """

    policy: str
    index: int
    suite_id: str
    held_out: bool
    matrix: ConfusionMatrix


@dataclass(frozen=True)
class RobustnessRow:
    """A perturbed suite against its unperturbed baseline: the change in success rate with its interval."""

    policy: str
    index: int
    suite_id: str
    label: str
    baseline: str
    rate: float
    baseline_rate: float
    diff: float
    low: float
    high: float
    held_out: bool = False
    """The suite differs from its baseline in the held-out wording of its instructions (`sort`)."""


@dataclass(frozen=True)
class ComparisonRow:
    """Two policies on the same suite and seeds; they differ only if the interval excludes zero."""

    suite_id: str
    policy_a: str
    policy_b: str
    rate_a: float
    rate_b: float
    diff: float
    low: float
    high: float

    @property
    def verdict(self) -> str:
        """One plain sentence on what the interval says."""
        if self.low > 0:
            return f"`{self.policy_a}` is better"
        if self.high < 0:
            return f"`{self.policy_b}` is better"
        return "No detectable difference"


@dataclass(frozen=True)
class CriterionRow:
    """One rubric criterion: its level, a description, whether it was met and the grader's sentence.

    Attributes:
        thresholds: `(suite, value, policy)` for a lower-bound threshold on one suite, once per policy it
            measures, which the success chart draws on that policy's row. Empty for any other criterion,
            and for the mean over several policies (no single row has to clear it).
    """

    level: str
    level_word: str
    met: bool
    text: str
    detail: str
    thresholds: tuple[tuple[str, float, str], ...] = ()


@dataclass(frozen=True)
class GalleryItem:
    """A failed episode with its media, paths relative to the report (`None` when the file is missing).

    Attributes:
        filmed: Whether the run recorded a video for it (its files may still be missing beside the report).
    """

    policy: str
    suite_id: str
    seed: int
    category: str
    title: str
    summary: str
    stage: str | None
    steps: int
    instruction: str | None
    filmed: bool
    video: str | None
    gif: str | None
    poster: str | None
    poster_file: Path | None


@dataclass(frozen=True)
class ReflectionView:
    """A reflection question and the learner's answer (`None` when it was not found)."""

    id: str
    prompt: str | None
    answer: str | None
    words: int


@dataclass(frozen=True)
class RetryBlocker:
    """An unmet criterion of the next grade level: what it asks, what was measured and what closes the gap."""

    requirement: str
    measured: str
    step: str


@dataclass(frozen=True)
class RetryExperiment:
    """One change to test next, chosen from a measured failure category.

    Attributes:
        key: The failure category, or `unclassified`.
        title: Its name in the report.
        count: Failed episodes in it, on the suites the blocking criterion reads.
        failures: All failed episodes there.
        evidence: What was measured, in one or two sentences.
        payoff: The most this change alone could do for the bar, or `""` when that cannot be computed.
        change: The one thing to change.
        baseline: The numbers to compare the next run with.
        seeds: A few episodes to watch first, e.g. `nominal 1018`.
        docs_path: The category's explanation on the docs site, or `""`.
    """

    key: str
    title: str
    count: int
    failures: int
    evidence: str
    payoff: str
    change: str
    baseline: str
    seeds: str
    docs_path: str


@dataclass(frozen=True)
class RetryView:
    """From the grade to the next attempt (`benchtop_grade.report._retry`); it never changes the grade.

    Attributes:
        level_word: The next grade level, e.g. `Merit`.
        blockers: Its unmet criteria.
        experiments: Changes to test, most frequent failure first; empty when no policy metric blocks.
        command: The command that grades the next attempt.
        note: How to test a change without tuning on the exam, or `""`.
    """

    level_word: str
    blockers: tuple[RetryBlocker, ...]
    experiments: tuple[RetryExperiment, ...]
    command: str
    note: str


@dataclass(frozen=True)
class ReportView:
    """Everything a report card shows, rendered by `report.markdown` and `report.html`.

    Attributes:
        notes: Caveats to show near the top, e.g. that the rubric file has changed since the run.
        threshold_note: A plain-language example of what a lower-bound threshold needs, or `""`.
        checks_only: The run graded no policy (ADR-052): the report shows the criteria, reflections and
            reproduction only, without the success, failure and gallery sections.
        confusion: Per-instruction confusion matrices of the `sort` suites (ADR-060), one per policy and
            suite.
        retry: What blocks the next grade level and what to test next; `None` when every criterion is met.
    """

    title: str
    project: str
    official: bool
    level: str
    level_word: str
    glyph: str
    created: str
    headline: SuiteRow | None
    stats: tuple[Stat, ...]
    policies: tuple[PolicyView, ...]
    suites: tuple[SuiteRow, ...]
    criteria: tuple[CriterionRow, ...]
    comparisons: tuple[ComparisonRow, ...]
    robustness: tuple[RobustnessRow, ...]
    funnels: tuple[FunnelView, ...]
    taxonomy: tuple[TaxonomyRow, ...]
    gallery: tuple[GalleryItem, ...]
    failures: int
    reflections: tuple[ReflectionView, ...]
    reflections_note: str
    commands: tuple[tuple[str, str], ...]
    run_spec: tuple[tuple[str, str], ...]
    environment: tuple[tuple[str, str], ...]
    notes: tuple[str, ...]
    threshold_note: str
    generator: str
    checks_only: bool = False
    confusion: tuple[ConfusionView, ...] = ()
    retry: RetryView | None = None

    @property
    def robustness_change(self) -> tuple[str, str]:
        """What the robustness rows change and what they are measured against, for titles and captions.

        `("perturbation", "the unperturbed suite")` for perturbation suites, `("held-out wording", "the same
        suite in the training wording")` for `sort`'s paraphrase suites (ADR-060), or a phrase for both.
        """
        held = any(r.held_out for r in self.robustness)
        perturbed = any(r.label != "held-out wording" for r in self.robustness)
        if held and not perturbed:
            return "held-out wording", "the same suite in the training wording"
        if held:
            return "perturbation or held-out wording", "its baseline suite"
        return "perturbation", "the unperturbed suite"


def target_text(row: SuiteRow) -> str:
    """Say how many episodes would narrow a suite's interval to ±0.05, e.g. `≈ 340 episodes`."""
    if row.to_target is None:
        return "more than 10,000 episodes"
    if row.to_target <= row.n:
        return f"already within ±{number(TARGET_HALF_WIDTH)}"
    return f"\N{ALMOST EQUAL TO} {row.to_target:,} episodes"
