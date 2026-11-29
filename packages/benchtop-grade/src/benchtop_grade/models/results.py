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
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, AwareDatetime, Field, JsonValue, StringConstraints, model_validator

from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_core.schema import StrictModel, VersionedModel
from benchtop_grade.models._common import (
    FailureCategory,
    Identifier,
    PerturbationSpec,
    PolicyName,
    ProjectId,
    Region,
    RelativePath,
    Sha256,
    Split,
    TaskName,
)
from benchtop_grade.models.criteria import Criterion, GradeLevel

__all__ = [
    "AchievedLevel",
    "Comparison",
    "CriterionResult",
    "EpisodeMetrics",
    "EpisodeRecord",
    "Grade",
    "PolicyKind",
    "PolicyRecord",
    "Results",
    "SuiteResult",
    "achieved_level",
]

_TOLERANCE: Final = 1e-9
"""Slack for comparing floats that were computed from the same counts (e.g. `rate == successes / n`)."""

Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegative = Annotated[float, Field(ge=0.0)]
Count = Annotated[int, Field(ge=0)]
Version = Annotated[str, StringConstraints(pattern=r"^[0-9][0-9A-Za-z.+!_-]{0,63}$")]

PolicyKind = Literal["lerobot_checkpoint", "callable", "expert", "replay"]
"""How a policy was loaded: a LeRobot checkpoint, a `module:object` callable, an expert or a replay."""

AchievedLevel = Literal["fail", "pass", "merit", "distinction"]
"""The grade earned; `fail` means the Pass criteria were not all met."""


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
    """

    seed: Annotated[int, Field(ge=0, lt=2**63)]
    success: bool
    stage_reached: Identifier | None
    failure_category: FailureCategory | None = None
    steps: Count
    metrics: EpisodeMetrics = EpisodeMetrics()
    video: RelativePath | None = None
    instruction: Annotated[str, StringConstraints(min_length=1, max_length=500)] | None = None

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


class SuiteResult(StrictModel):
    """One policy's episodes on one suite, with their summary.

    Attributes:
        suite_id: The rubric suite.
        task: Task that was run.
        split: Seed split the seeds came from.
        region: Workspace region objects were placed in.
        perturbation: Perturbation applied, if any.
        n: Number of episodes.
        successes: Number of successful episodes.
        rate: Success rate, `successes / n`.
        lb95: Lower bound of the 95% Wilson interval of the success rate.
        ub95: Upper bound of the 95% Wilson interval.
        stage_funnel: Stage → number of episodes that entered it, in task stage order (empty when the task
            reports no stages). Every episode's `stage_reached` must be one of these stages.
        taxonomy_counts: Failure category → number of failed episodes in it (zero counts may be left out).
        episodes: Every episode, one per seed.
    """

    suite_id: Identifier
    task: TaskName
    split: Split
    region: Region = "in_distribution"
    perturbation: PerturbationSpec | None = None
    n: Annotated[int, Field(ge=1)]
    successes: Count
    rate: Fraction
    lb95: Fraction
    ub95: Fraction
    stage_funnel: dict[Identifier, Count] = Field(default_factory=dict)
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
        if abs(self.rate - self.successes / self.n) > _TOLERANCE:
            problems.append(f"rate is {self.rate} but successes / n is {self.successes / self.n}")
        if not self.lb95 - _TOLERANCE <= self.rate <= self.ub95 + _TOLERANCE:
            problems.append(f"the interval [{self.lb95}, {self.ub95}] does not contain the rate {self.rate}")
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
        if not self.stage_funnel:
            return []
        order = list(self.stage_funnel)
        unknown = sorted({e.stage_reached for e in self.episodes if e.stage_reached is not None} - set(order))
        if unknown:
            return [f"episodes reached stages {unknown} that are not in stage_funnel {order}"]
        index = {stage: i for i, stage in enumerate(order)}
        furthest = [index[e.stage_reached] for e in self.episodes if e.stage_reached is not None]
        expected = {stage: sum(reached >= i for reached in furthest) for i, stage in enumerate(order)}
        if expected != self.stage_funnel:
            return [f"stage_funnel {self.stage_funnel} does not match the episodes {expected}"]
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
        if self.ref.startswith(("/", "~")) or (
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


class Comparison(StrictModel):
    """The difference in success rate between two policies on the same suite and seeds (PLAN §7.5).

    Attributes:
        suite_id: The suite both policies ran.
        policy_a: First policy.
        policy_b: Second policy.
        rate_a: Success rate of `policy_a`.
        rate_b: Success rate of `policy_b`.
        diff: `rate_a - rate_b`.
        diff_lb95: Lower bound of the 95% Newcombe interval of the difference.
        diff_ub95: Upper bound of that interval. The policies differ only if it excludes zero.
    """

    suite_id: Identifier
    policy_a: PolicyName
    policy_b: PolicyName
    rate_a: Fraction
    rate_b: Fraction
    diff: Annotated[float, Field(ge=-1.0, le=1.0)]
    diff_lb95: Annotated[float, Field(ge=-1.0, le=1.0)]
    diff_ub95: Annotated[float, Field(ge=-1.0, le=1.0)]

    @model_validator(mode="after")
    def _check_values(self) -> Self:
        if self.policy_a == self.policy_b:
            msg = f"comparison on `{self.suite_id}` compares `{self.policy_a}` with itself"
            raise ValueError(msg)
        if abs(self.diff - (self.rate_a - self.rate_b)) > _TOLERANCE:
            msg = f"comparison on `{self.suite_id}`: diff {self.diff} is not rate_a - rate_b"
            raise ValueError(msg)
        if not self.diff_lb95 - _TOLERANCE <= self.diff <= self.diff_ub95 + _TOLERANCE:
            msg = (
                f"comparison on `{self.suite_id}`: [{self.diff_lb95}, {self.diff_ub95}] does not contain diff"
            )
            raise ValueError(msg)
        return self


class CriterionResult(StrictModel):
    """Whether one rubric criterion was met.

    Attributes:
        level: The grade level the criterion belongs to.
        criterion: The criterion, as written in the rubric.
        met: Whether it was met.
        observed: The measured value (metric, check value or word count), if any.
        detail: One plain-language sentence for the report, e.g. "lower bound 0.64 ≥ 0.60 on 100 episodes".
    """

    level: GradeLevel
    criterion: Criterion
    met: bool
    observed: float | None = None
    detail: Annotated[str, StringConstraints(max_length=1000)] = ""


def achieved_level(criteria: Iterable[CriterionResult]) -> AchievedLevel:
    """Return the highest grade whose criteria, and every lower level's, are all met.

    Levels are cumulative (PLAN §7.2): Merit requires Pass and Distinction requires Merit. A level with no
    criteria cannot be earned.

    Args:
        criteria: The criterion results of a run.

    Returns:
        `fail`, `pass`, `merit` or `distinction`.
    """
    results = list(criteria)
    achieved: AchievedLevel = "fail"
    for level in ("pass", "merit", "distinction"):
        at_level = [result for result in results if result.level == level]
        if not at_level or not all(result.met for result in at_level):
            break
        achieved = level
    return achieved


class Grade(StrictModel):
    """The grade of a run and the criterion results it was derived from.

    Attributes:
        level: The grade earned; always `achieved_level(criteria)`.
        criteria: One result per rubric criterion, Pass first.
    """

    level: AchievedLevel
    criteria: list[CriterionResult]

    @model_validator(mode="after")
    def _check_level(self) -> Self:
        expected = achieved_level(self.criteria)
        if self.level != expected:
            msg = f"grade level is `{self.level}` but the criterion results earn `{expected}`"
            raise ValueError(msg)
        return self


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
        official: `False` for practice runs (e.g. `--episodes` overrides); only official runs earn a grade.
        fingerprint: Machine and software the run used.
        policies: Each graded policy and its suite results, the rubric's primary policy first.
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
    official: bool = True
    fingerprint: EnvironmentFingerprint
    policies: Annotated[list[PolicyRecord], Field(min_length=1)]
    comparisons: list[Comparison] = Field(default_factory=list)
    grade: Grade

    def policy(self, policy_id: str) -> PolicyRecord | None:
        """Return the record of a policy, or `None` if it was not graded."""
        return next((policy for policy in self.policies if policy.id == policy_id), None)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        problems = []
        ids = [policy.id for policy in self.policies]
        if len(set(ids)) != len(ids):
            problems.append(f"policies lists a policy more than once: {ids}")
        used = {suite.task for policy in self.policies for suite in policy.suites}
        if missing := sorted(used - set(self.task_versions)):
            problems.append(f"task_versions has no version for {', '.join(missing)}")
        keys = [(c.suite_id, c.policy_a, c.policy_b) for c in self.comparisons]
        if len(set(keys)) != len(keys):
            problems.append("comparisons lists the same suite and pair of policies more than once")
        problems += [
            problem for comparison in self.comparisons for problem in self._comparison_problems(comparison)
        ]
        if problems:
            raise ValueError("; ".join(problems))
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
            if abs(suite.rate - rate) > _TOLERANCE:
                return [f"{where}: rate of `{name}` is {rate} but its suite result says {suite.rate}"]
            sides.append(suite)
        if sides[0].seeds != sides[1].seeds:
            return [f"{where}: the two policies ran different seeds; compare them on the same seeds"]
        return []
