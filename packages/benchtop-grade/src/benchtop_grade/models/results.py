# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`results.json`: everything one grading run measured, and the grade it earned (ARCHITECTURE §5.2).

A [Results][benchtop_grade.models.Results] document holds, per graded policy, one
[SuiteResult][benchtop_grade.models.SuiteResult] per suite with every
[EpisodeRecord][benchtop_grade.models.EpisodeRecord], plus comparisons between policies, the
[Grade][benchtop_grade.models.Grade] and the environment fingerprint. Summary numbers are checked against the
episodes they summarise, so a hand-edited or truncated file does not validate.
"""

from collections import Counter
from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, AwareDatetime, Field, JsonValue, StringConstraints, model_validator

from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_core.schema import Location, StrictModel, VersionedModel, raise_problems
from benchtop_core.stats import Interval, newcombe_interval, wilson_interval
from benchtop_grade.models._common import (
    BOUND_TOLERANCE,
    RESULTS_CONFIDENCE,
    TOLERANCE,
    Count,
    FailureCategory,
    Fraction,
    Identifier,
    InstructionSet,
    NonNegative,
    PerturbationSpec,
    PolicyName,
    ProjectId,
    Region,
    RelativePath,
    Sha256,
    Split,
    TaskName,
)
from benchtop_grade.models.grade import Comparison, Grade

__all__ = [
    "EpisodeMetrics",
    "EpisodeRecord",
    "PolicyKind",
    "PolicyRecord",
    "Results",
    "StageCount",
    "SuiteResult",
]

Version = Annotated[str, StringConstraints(pattern=r"^[0-9][0-9A-Za-z.+!_-]{0,63}$")]

PolicyKind = Literal["lerobot_checkpoint", "callable", "expert", "replay"]
"""How a policy was loaded: a LeRobot checkpoint, a `module:object` callable, an expert or a replay."""


class EpisodeMetrics(StrictModel):
    """Measurements of one episode (PLAN §6.5). A metric that does not apply to the task is `None`.

    Attributes:
        time_to_success: Seconds from reset to the first successful step; `None` unless the episode succeeded.
        path_length_m: Distance travelled by the gripper tip, in metres.
        joint_jerk: Mean absolute joint jerk, in degrees per second cubed.
        max_contact_force: Largest contact force on the arm, in newtons.
        collisions_with_obstacle: Steps in contact with the obstacle (`obstacle_place`).
        drops: Times a grasped object was dropped.
        wrong_object: Whether a cube other than the named one was moved into the box (`sort`).
        final_object_error_m: Distance from the object to its target at the end, in metres.
        route: Which way around the wall the object went (`obstacle_place`), e.g. `left`.
        objects_in_box: The cubes in the box when the episode ended (`sort`: colour words in scene order,
            e.g. `["red"]`; empty when the box was empty). With `EpisodeRecord.named_object` it places the
            episode in the per-instruction confusion matrix.
    """

    time_to_success: NonNegative | None = None
    path_length_m: NonNegative | None = None
    joint_jerk: NonNegative | None = None
    max_contact_force: NonNegative | None = None
    collisions_with_obstacle: Count | None = None
    drops: Count | None = None
    wrong_object: bool | None = None
    final_object_error_m: NonNegative | None = None
    route: Identifier | None = None
    objects_in_box: list[Identifier] | None = None

    @model_validator(mode="after")
    def _check_objects(self) -> Self:
        if self.objects_in_box is not None and len(set(self.objects_in_box)) != len(self.objects_in_box):
            msg = f"objects_in_box lists an object twice: {self.objects_in_box}"
            raise ValueError(msg)
        return self


class EpisodeRecord(StrictModel):
    """One episode: its seed, outcome, furthest stage, failure category and metrics.

    Attributes:
        seed: The episode seed; the episode is fully determined by it, the suite and the policy.
        success: Whether the full success condition held (the episode ends on the first step it does).
        stage_reached: Furthest task stage the episode entered, or `None` if it never entered the first one.
        failure_category: Automatically assigned failure category; `None` for successes and for failures the
            classifier could not place.
        steps: Number of environment steps taken.
        metrics: Measurements of the episode.
        video: Path of the episode video inside the run folder, if one was recorded.
        instruction: The language instruction the policy was given, if the task has one.
        named_object: The object that instruction names (`sort`: the cube's colour word, e.g. `red`), the
            row of the per-instruction confusion matrix and the key of `group_by: named_object`.
    """

    seed: Annotated[int, Field(ge=0, lt=2**63)]
    success: bool
    stage_reached: Identifier | None
    failure_category: FailureCategory | None = None
    steps: Count
    metrics: EpisodeMetrics = EpisodeMetrics()
    video: RelativePath | None = None
    instruction: Annotated[str, StringConstraints(min_length=1, max_length=500)] | None = None
    named_object: Identifier | None = None

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        if self.success and self.failure_category is not None:
            msg = f"episode {self.seed} succeeded but has failure category `{self.failure_category}`"
            raise ValueError(msg)
        if self.success and self.stage_reached is None:
            msg = f"episode {self.seed} succeeded but reached no stage"
            raise ValueError(msg)
        if not self.success and self.metrics.time_to_success is not None:
            msg = f"episode {self.seed} failed but has a time_to_success"
            raise ValueError(msg)
        return self


class StageCount(StrictModel):
    """One row of a stage funnel.

    Attributes:
        stage: A task stage, e.g. `grasp`.
        entered: Episodes whose furthest stage is this one or a later one.
    """

    stage: Identifier
    entered: Count


class SuiteResult(StrictModel):
    """One policy's episodes on one suite, with their summary.

    Attributes:
        suite_id: The rubric suite.
        task: Task that was run.
        split: Seed split the seeds came from.
        region: Workspace region objects were placed in.
        perturbation: Perturbation applied, if any.
        instructions: `sort` only: which instruction wordings the episodes used (`None`: the task's default,
            the training templates).
        n: Number of episodes.
        successes: Number of successful episodes.
        rate: Success rate, `successes / n`.
        lb95: Lower bound of the 95% Wilson interval of the success rate, as
            `benchtop_core.stats.wilson_interval(successes, n)` computes it (to within 1e-4, so four decimals
            suffice).
        ub95: Upper bound of the 95% Wilson interval, to the same precision.
        stage_funnel: Every task stage in order, with how many episodes entered it. Required whenever an
            episode reached a stage; each `stage_reached` must be listed, and a success reaches the last one.
        taxonomy_counts: Failure category → number of failed episodes in it (zero counts may be left out).
        episodes: Every episode, one per seed.
    """

    suite_id: Identifier
    task: TaskName
    split: Split
    region: Region = "in_distribution"
    perturbation: PerturbationSpec | None = None
    instructions: InstructionSet | None = None
    n: Annotated[int, Field(ge=1)]
    successes: Count
    rate: Fraction
    lb95: Fraction
    ub95: Fraction
    stage_funnel: list[StageCount] = Field(default_factory=list)
    taxonomy_counts: dict[FailureCategory, Count] = Field(default_factory=dict)
    episodes: list[EpisodeRecord]

    @property
    def seeds(self) -> frozenset[int]:
        """The seeds of this suite's episodes."""
        return frozenset(episode.seed for episode in self.episodes)

    @model_validator(mode="after")
    def _check_summary(self) -> Self:
        problems = []
        if len(self.episodes) != self.n:
            problems.append(f"n is {self.n} but {len(self.episodes)} episodes are recorded")
        if len(self.seeds) != len(self.episodes):
            problems.append("an episode seed appears more than once")
        counted = sum(episode.success for episode in self.episodes)
        if self.successes != counted:
            problems.append(f"successes is {self.successes} but {counted} episodes succeeded")
        if abs(self.rate - self.successes / self.n) > TOLERANCE:
            problems.append(f"rate is {self.rate} but successes / n is {self.successes / self.n}")
        if not self.lb95 - TOLERANCE <= self.rate <= self.ub95 + TOLERANCE:
            problems.append(f"the interval [{self.lb95}, {self.ub95}] does not contain the rate {self.rate}")
        if self.successes <= self.n == len(self.episodes) and (
            mismatch := _bound_mismatch(
                ("lb95", "ub95"),
                (self.lb95, self.ub95),
                wilson_interval(self.successes, self.n, confidence=RESULTS_CONFIDENCE),
                f"the {RESULTS_CONFIDENCE:.0%} Wilson interval of {self.successes}/{self.n}",
            )
        ):
            problems.append(
                f"{mismatch}; recompute it with "
                f"`benchtop_core.stats.wilson_interval({self.successes}, {self.n})`"
            )
        categories = Counter(e.failure_category for e in self.episodes if e.failure_category is not None)
        if {k: v for k, v in self.taxonomy_counts.items() if v} != dict(categories):
            problems.append(
                f"taxonomy_counts {self.taxonomy_counts} do not match the episodes {dict(categories)}"
            )
        problems += self._funnel_problems()
        if problems:
            raise ValueError(f"suite `{self.suite_id}`: " + "; ".join(problems))
        return self

    def _funnel_problems(self) -> list[str]:
        order = [entry.stage for entry in self.stage_funnel]
        reached = [e.stage_reached for e in self.episodes if e.stage_reached is not None]
        if len(set(order)) != len(order):
            return [f"stage_funnel lists a stage more than once: {order}"]
        if not order:
            return ["stage_funnel is empty but episodes reached stages"] if reached else []
        if unknown := sorted(set(reached) - set(order)):
            return [f"episodes reached stages {unknown} that are not in stage_funnel {order}"]
        if any(e.success and e.stage_reached != order[-1] for e in self.episodes):
            return [f"a successful episode did not reach the last stage `{order[-1]}`"]
        index = {stage: i for i, stage in enumerate(order)}
        furthest = [index[stage] for stage in reached]
        expected = [sum(i <= f for f in furthest) for i in range(len(order))]
        if expected != [entry.entered for entry in self.stage_funnel]:
            listed = ", ".join(f"{stage} {count}" for stage, count in zip(order, expected, strict=True))
            return [f"stage_funnel does not match the episodes, which give {listed}"]
        return []


class PolicyRecord(StrictModel):
    """A graded policy and its results on every suite that was run.

    Attributes:
        id: The policy's name (`policy` when the rubric grades one unnamed policy).
        kind: How it was loaded.
        ref: What was loaded: a Hub id, a path relative to the project, a `module:object` or an expert name.
            Never an absolute path (it would leak the user's home folder).
        checkpoint_sha256: SHA-256 of the checkpoint weights, for checkpoints.
        config_summary: A few configuration facts shown in the report (policy type, chunk size, ...).
        suites: One result per suite, in rubric order.
    """

    id: PolicyName
    kind: PolicyKind
    ref: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    checkpoint_sha256: Sha256 | None = None
    config_summary: dict[str, JsonValue] = Field(default_factory=dict)
    suites: list[SuiteResult]

    @model_validator(mode="after")
    def _check_suites(self) -> Self:
        if self.ref.startswith(("/", "~", "\\", "file:")) or (
            len(self.ref) > 1 and self.ref[1] == ":" and self.ref[0].isalpha()
        ):
            msg = (
                f"policy `{self.id}`: ref {self.ref!r} is an absolute path; record it relative to the project"
            )
            raise ValueError(msg)
        ids = [suite.suite_id for suite in self.suites]
        if len(set(ids)) != len(ids):
            msg = f"policy `{self.id}` has more than one result for a suite: {ids}"
            raise ValueError(msg)
        return self

    def suite(self, suite_id: str) -> SuiteResult | None:
        """Return this policy's result on a suite, or `None` if the suite was not run."""
        return next((suite for suite in self.suites if suite.suite_id == suite_id), None)


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


class Results(VersionedModel):
    """A grading run: what was graded, on which machine and software, every episode, and the grade.

    Attributes:
        schema_version: Version of the results format.
        project: Project folder name.
        rubric_sha256: SHA-256 of the `rubric.yaml` bytes the run used.
        created_at_utc: When the run finished, in UTC.
        benchtop_version: Version of `benchtop-grade`.
        sim_version: Version of `benchtop-sim`.
        task_versions: Task → `task_version` it ran at; a newer task version makes the result stale.
        exam_salt: Salt the exam seeds were derived from.
        seed_list_sha256: SHA-256 of the seed lists, so `--verify` can tell the same seeds were used.
        official: Whether this is an official run. `False` for practice runs (e.g. `--episodes` overrides):
            their grade is what the run would earn and is reported as practice, never as the official grade.
        fingerprint: Machine and software the run used.
        policies: Each graded policy and its suite results, the rubric's primary policy first. Empty for a
            checks-only rubric (ADR-052), whose grade comes from the hand-in alone; see `checks_only`.
        comparisons: Differences between pairs of policies.
        grade: The grade and per-criterion results.
    """

    schema_version: Literal[1] = 1
    project: ProjectId
    rubric_sha256: Sha256
    created_at_utc: Annotated[AwareDatetime, AfterValidator(_as_utc)]
    benchtop_version: Version
    sim_version: Version
    task_versions: dict[TaskName, Annotated[int, Field(ge=1)]]
    exam_salt: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    seed_list_sha256: Sha256
    official: bool
    fingerprint: EnvironmentFingerprint
    policies: list[PolicyRecord]
    comparisons: list[Comparison] = Field(default_factory=list)
    grade: Grade

    @property
    def checks_only(self) -> bool:
        """Whether the run graded no policy (a checks-only rubric such as P0's, ADR-052)."""
        return not self.policies

    @property
    def primary_suites(self) -> list[SuiteResult]:
        """The primary policy's suite results, which the seed list covers; empty for a checks-only run."""
        return self.policies[0].suites if self.policies else []

    def policy(self, policy_id: str) -> PolicyRecord | None:
        """Return the record of a policy, or `None` if it was not graded."""
        return next((policy for policy in self.policies if policy.id == policy_id), None)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        problems: list[tuple[Location, str]] = []
        ids = [policy.id for policy in self.policies]
        if len(set(ids)) != len(ids):
            problems.append((("policies",), f"policies lists a policy more than once: {ids}"))
        if not self.policies and (self.task_versions or self.comparisons):
            message = "a run that graded no policy (checks only) has no task_versions or comparisons"
            problems.append((("policies",), message))
        used = {suite.task for policy in self.policies for suite in policy.suites}
        if missing := sorted(used - set(self.task_versions)):
            problems.append((("task_versions",), f"task_versions has no version for {', '.join(missing)}"))
        seen: set[tuple[str, frozenset[str]]] = set()
        for i, comparison in enumerate(self.comparisons):
            key = (comparison.suite_id, frozenset((comparison.policy_a, comparison.policy_b)))
            if key in seen:
                problems.append((("comparisons", i), "the same suite and pair of policies is compared twice"))
            seen.add(key)
            problems += [(("comparisons", i), problem) for problem in self._comparison_problems(comparison)]
        raise_problems(problems)
        return self

    def _comparison_problems(self, comparison: Comparison) -> list[str]:
        where = f"comparison on `{comparison.suite_id}`"
        sides = []
        for name, rate in (
            (comparison.policy_a, comparison.rate_a),
            (comparison.policy_b, comparison.rate_b),
        ):
            policy = self.policy(name)
            suite = policy.suite(comparison.suite_id) if policy else None
            if suite is None:
                return [f"{where}: policy `{name}` has no result on that suite"]
            if abs(suite.rate - rate) > TOLERANCE:
                return [f"{where}: rate of `{name}` is {rate} but its suite result says {suite.rate}"]
            sides.append(suite)
        a, b = sides
        if a.seeds != b.seeds:
            return [f"{where}: the two policies ran different seeds; compare them on the same seeds"]
        if mismatch := _bound_mismatch(
            ("diff_lb95", "diff_ub95"),
            (comparison.diff_lb95, comparison.diff_ub95),
            newcombe_interval(a.successes, a.n, b.successes, b.n, confidence=RESULTS_CONFIDENCE),
            f"the {RESULTS_CONFIDENCE:.0%} Newcombe interval of "
            f"{a.successes}/{a.n} minus {b.successes}/{b.n}",
        ):
            call = f"benchtop_core.stats.newcombe_interval({a.successes}, {a.n}, {b.successes}, {b.n})"
            return [f"{where}: {mismatch}; recompute it with `{call}`"]
        return []


def _bound_mismatch(
    names: tuple[str, str], stored: tuple[float, float], expected: Interval, what: str
) -> str | None:
    """Say how stored interval bounds differ from the recomputed interval, or return `None` if they agree.

    Args:
        names: Field names of the lower and upper bound.
        stored: The stored lower and upper bound.
        expected: The interval recomputed from the counts.
        what: What `expected` is, e.g. "the 95% Wilson interval of 6/10".

    Returns:
        `None` when both bounds are within `BOUND_TOLERANCE` of `expected`, otherwise one clause naming
        the stored bounds, the expected ones (to four decimals) and the likely cause.
    """
    if all(abs(s - e) <= BOUND_TOLERANCE for s, e in zip(stored, (expected.low, expected.high), strict=True)):
        return None
    low, high = stored
    return (
        f"[{names[0]}, {names[1]}] is [{low:.6g}, {high:.6g}] but {what} is "
        f"[{expected.low:.4f}, {expected.high:.4f}] "
        "(edited, or computed with another method or confidence level)"
    )
