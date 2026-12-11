# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The rubric: what `benchtop grade` runs for a project and what each grade level needs (ARCHITECTURE §5.1).

Every project has a `rubric.yaml` validated by [Rubric][benchtop_grade.models.Rubric]. A rubric lists *suites*
(a task, a seed split, an optional perturbation and an episode count), the *criteria* for Pass, Merit and
Distinction, and the *artifacts*, *reflections* and *checks* those criteria refer to. Every cross-reference is
checked when the rubric loads, so a typo fails before any episode runs.
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import ConfigDict, Discriminator, Field, StringConstraints, Tag, model_validator

from benchtop_core.schema import Location, StrictModel, VersionedModel, raise_problems
from benchtop_grade.models._common import (
    DEFAULT_POLICY,
    Identifier,
    InstructionSet,
    PerturbationSpec,
    PolicyName,
    ProjectId,
    Region,
    RelativePath,
    Split,
    TaskName,
)
from benchtop_grade.models.criteria import (
    GROUP_TASKS,
    METRIC_TASKS,
    ArtifactCriterion,
    Criterion,
    GradeLevel,
    MetricCriterion,
    ReflectionCriterion,
)

__all__ = [
    "ArtifactSpec",
    "Check",
    "ComparisonArtifact",
    "DatasetArtifact",
    "FileArtifact",
    "GradeCriteria",
    "ImageArtifact",
    "PolicyInput",
    "Reflection",
    "Rubric",
    "Suite",
    "Text",
    "VideoArtifact",
]

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
"""Prose written by a rubric author: trimmed, non-empty, at most 2,000 characters."""

Salt = Annotated[str, StringConstraints(min_length=1, max_length=200, pattern=r"^\S(.*\S)?$")]
"""An exam salt: 1 to 200 characters with no space at either end (`Results.exam_salt` stores it)."""

PolicyInput = Literal["state", "environment_state", "front", "wrist", "language"]
"""What a policy may observe: joint state, object state, the `front`/`wrist` cameras, the instruction."""


class Suite(StrictModel):
    """A set of episodes graded together: a task, a seed split, an optional perturbation and a count.

    Attributes:
        id: Name used by criteria and in the report, e.g. `nominal` or `mass`.
        task: The task; defaults to the rubric's `task`.
        split: Seed split; grading uses `exam`.
        episodes: Number of episodes (default 100 for CPU projects; PLAN §7.2, provisional).
        perturbation: Perturbation applied to every episode, if any.
        region: Workspace region the objects are placed in.
        instructions: `sort` only: word every episode with the `train` templates or the `held_out`
            paraphrases (P6 Distinction). `None` uses the task's default, the training templates. The scenes
            and the named cubes do not depend on it, so two suites on the same seeds differ only in wording.
    """

    id: Identifier
    task: TaskName | None = None
    split: Split = "exam"
    episodes: Annotated[int, Field(ge=1, le=10_000)] = 100
    perturbation: PerturbationSpec | None = None
    region: Region = "in_distribution"
    instructions: InstructionSet | None = None


class _Artifact(StrictModel):
    """Fields every artifact has.

    Attributes:
        id: Name used by criteria and in the report.
        kind: What sort of artifact it is; decides the other fields.
        description: What the artifact shows, in one sentence for the report.
        path: Where the learner saves it, relative to the project folder.
    """

    id: Identifier
    description: Text | None = None


class ImageArtifact(_Artifact):
    """An image file (PNG, JPEG, SVG or WebP), e.g. a scaling plot."""

    kind: Literal["image"]
    path: Annotated[RelativePath, StringConstraints(pattern=r"(?i)\.(png|jpe?g|svg|webp)$")]


class VideoArtifact(_Artifact):
    """A video file (MP4, WebM or GIF), e.g. evidence of a real-arm run."""

    kind: Literal["video"]
    path: Annotated[RelativePath, StringConstraints(pattern=r"(?i)\.(mp4|webm|gif)$")]


class FileArtifact(_Artifact):
    """Any other file, e.g. a notebook or a written analysis."""

    kind: Literal["file"]
    path: RelativePath


class DatasetArtifact(_Artifact):
    """A LeRobot dataset folder, checked by the dataset doctor."""

    kind: Literal["dataset"]
    path: RelativePath


class ComparisonArtifact(_Artifact):
    """A comparison of two named policies on the same suites and seeds (PLAN §7.5).

    The two policies must be different checkpoints when both are checkpoints (ADR-063).

    Attributes:
        policies: The two policies, both listed in the rubric's `policies`.
        suites: Suites to compare them on.
        ablated_cameras: Cameras the first policy reads and the second must not: the comparison is then an
            ablation (P4's wrist camera), met only when each checkpoint's declared inputs show it.
    """

    kind: Literal["comparison"]
    policies: tuple[PolicyName, PolicyName]
    suites: Annotated[list[Identifier], Field(min_length=1)]
    ablated_cameras: list[Literal["front", "wrist"]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_policies(self) -> Self:
        if self.policies[0] == self.policies[1]:
            msg = f"a comparison needs two different policies, got {list(self.policies)}"
            raise ValueError(msg)
        if len(set(self.suites)) != len(self.suites):
            msg = f"`suites` lists a suite twice: {self.suites}"
            raise ValueError(msg)
        if len(set(self.ablated_cameras)) != len(self.ablated_cameras):
            msg = f"`ablated_cameras` lists a camera twice: {self.ablated_cameras}"
            raise ValueError(msg)
        return self


_ARTIFACT_KINDS: Final = ("image", "video", "file", "dataset", "comparison")


def _artifact_kind(value: object) -> str | None:
    kind = value.get("kind") if isinstance(value, Mapping) else getattr(value, "kind", None)
    return f"<{kind}>" if kind in _ARTIFACT_KINDS else None


# Tags are written `<kind>` so error locations read `artifacts[0].path`, not `artifacts[0].image.path`.
ArtifactSpec = Annotated[
    Annotated[ImageArtifact, Tag("<image>")]
    | Annotated[VideoArtifact, Tag("<video>")]
    | Annotated[FileArtifact, Tag("<file>")]
    | Annotated[DatasetArtifact, Tag("<dataset>")]
    | Annotated[ComparisonArtifact, Tag("<comparison>")],
    Discriminator(
        _artifact_kind,
        custom_error_type="artifact_kind",
        custom_error_message="an artifact needs `kind`: one of image, video, file, dataset or comparison",
    ),
]
"""Something the learner produces besides the graded policy; its `kind` decides the other fields."""


class Reflection(StrictModel):
    """A question the learner answers in writing.

    Attributes:
        id: Name used by criteria.
        prompt: The question, shown in the report next to the answer.
    """

    id: Identifier
    prompt: Text


class Check(StrictModel):
    """A project-specific measurement, such as forward-kinematics error or a quiz score.

    Attributes:
        id: Name used by criteria.
        description: What is measured, in one sentence, shown in the report.
        unit: Unit of the value, e.g. `mm` or `%`, if any.
    """

    id: Identifier
    description: Text
    unit: Annotated[str, StringConstraints(max_length=16)] | None = None


class GradeCriteria(StrictModel):
    """Criteria per grade level. Levels are cumulative: Merit requires Pass, Distinction requires Merit.

    Attributes:
        pass_: Criteria for Pass, written `pass:` in the file (at least one).
        merit: Additional criteria for Merit.
        distinction: Additional criteria for Distinction; needs Merit criteria too.
    """

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True, serialize_by_alias=True)

    pass_: Annotated[list[Criterion], Field(alias="pass", min_length=1)]
    merit: list[Criterion] = Field(default_factory=list)
    distinction: list[Criterion] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_levels(self) -> Self:
        if self.distinction and not self.merit:
            msg = "`distinction` has criteria but `merit` has none: Distinction requires Merit"
            raise ValueError(msg)
        return self

    def by_level(self) -> Iterator[tuple[GradeLevel, Criterion]]:
        """Yield `(level, criterion)` for every criterion, Pass first."""
        levels: tuple[tuple[GradeLevel, list[Criterion]], ...] = (
            ("pass", self.pass_),
            ("merit", self.merit),
            ("distinction", self.distinction),
        )
        for level, criteria in levels:
            for criterion in criteria:
                yield level, criterion


def _duplicates(ids: Iterable[str]) -> list[str]:
    return sorted(item for item, count in Counter(ids).items() if count > 1)


def _known(ids: Iterable[str]) -> str:
    listed = ", ".join(sorted(ids))
    return listed or "none defined"


class Rubric(VersionedModel):
    """A project's `rubric.yaml`: suites to run, criteria per grade level, and what the criteria refer to.

    Attributes:
        schema_version: Version of the rubric format.
        project: Project folder name, e.g. `p3_first_policy`.
        title: Project title shown in the report.
        task: Default task for suites that do not name one.
        exam_salt: Salt the exam seeds are derived from (PLAN §6.4). `None` uses the project id; see
            `salt`. Changing it changes every exam seed, so earlier results no longer verify.
        policies: Names of the policies this project grades together (`--policy NAME=PATH`), primary first.
            Empty means one unnamed policy, called `policy`.
        policy_inputs: What the graded policy may observe; at least one when there are suites, none
            otherwise.
        image_size: Camera image size as `[height, width]` in pixels.
        suites: The suites to run. Empty for a checks-only project such as P0, which grades no policy, only
            its `checks`, artifacts and reflections (ADR-052).
        grades: Criteria for Pass, Merit and Distinction.
        artifacts: Files and comparisons the learner produces.
        reflections: Questions the learner answers in writing.
        checks: Project-specific measurements used by `check` criteria.
    """

    schema_version: Literal[1] = 1
    project: ProjectId
    title: Text
    task: TaskName | None = None
    exam_salt: Salt | None = None
    policies: list[PolicyName] = Field(default_factory=list)
    policy_inputs: list[PolicyInput] = Field(default_factory=list)
    image_size: tuple[Annotated[int, Field(ge=16, le=1024)], Annotated[int, Field(ge=16, le=1024)]] = (
        128,
        128,
    )
    suites: list[Suite] = Field(default_factory=list)
    grades: GradeCriteria
    artifacts: list[ArtifactSpec] = Field(default_factory=list)
    reflections: list[Reflection] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)

    @property
    def salt(self) -> str:
        """The exam salt suites are graded with: `exam_salt`, or the project id when it is not set."""
        return self.exam_salt if self.exam_salt is not None else self.project

    @property
    def grades_policy(self) -> bool:
        """Whether grading runs a policy: `False` for a checks-only rubric, which has no suites."""
        return bool(self.suites)

    @property
    def primary_policy(self) -> str:
        """The policy criteria measure when they do not name one."""
        return self.policies[0] if self.policies else DEFAULT_POLICY

    def suite(self, suite_id: str) -> Suite:
        """Return the suite with this id.

        Raises:
            KeyError: No suite has this id.
        """
        for suite in self.suites:
            if suite.id == suite_id:
                return suite
        raise KeyError(suite_id)

    def task_of(self, suite: Suite) -> TaskName:
        """Return the task a suite runs: its own `task`, else the rubric's."""
        task = suite.task or self.task
        if task is None:  # pragma: no cover  (validation guarantees a task)
            raise ValueError(suite.id)
        return task

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        problems = self._duplicate_problems() + self._policy_shape_problems()
        problems += [
            (
                ("suites", i, "task"),
                f"suite `{suite.id}` has no task: set `task` here or at the top of the rubric",
            )
            for i, suite in enumerate(self.suites)
            if suite.task is None and self.task is None
        ]
        if "language" in self.policy_inputs and "sort" not in {
            suite.task or self.task for suite in self.suites
        }:
            problems.append((("policy_inputs",), "`language` is only given to policies on the `sort` task"))
        problems += [
            (
                ("suites", i, "instructions"),
                f"suite `{suite.id}` sets `instructions`, which only the `sort` task has, "
                f"not `{suite.task or self.task}`",
            )
            for i, suite in enumerate(self.suites)
            if suite.instructions is not None and (suite.task or self.task) != "sort"
        ]
        levels = (
            ("pass", self.grades.pass_),
            ("merit", self.grades.merit),
            ("distinction", self.grades.distinction),
        )
        for level, criteria in levels:
            for i, criterion in enumerate(criteria):
                problems += [
                    (("grades", level, i, *loc), msg) for loc, msg in self._criterion_problems(criterion)
                ]
        for i, artifact in enumerate(self.artifacts):
            if isinstance(artifact, ComparisonArtifact):
                problems += [
                    (("artifacts", i, *loc), msg) for loc, msg in self._comparison_problems(artifact)
                ]
        raise_problems(problems)
        return self

    def _duplicate_problems(self) -> list[tuple[Location, str]]:
        groups: tuple[tuple[str, Iterable[str]], ...] = (
            ("policies", self.policies),
            ("policy_inputs", self.policy_inputs),
            ("suites", (suite.id for suite in self.suites)),
            ("artifacts", (artifact.id for artifact in self.artifacts)),
            ("reflections", (reflection.id for reflection in self.reflections)),
            ("checks", (check.id for check in self.checks)),
        )
        return [
            ((name,), f"{name} lists {', '.join(dupes)} more than once")
            for name, ids in groups
            if (dupes := _duplicates(ids))
        ]

    def _policy_shape_problems(self) -> list[tuple[Location, str]]:
        if self.suites:
            if self.policy_inputs:
                return []
            return [(("policy_inputs",), "a rubric with suites needs at least one policy input")]
        reason = "the rubric has no suites, so it grades no policy (a checks-only project)"
        return [
            ((name,), f"must be empty: {reason}")
            for name, value in (("policy_inputs", self.policy_inputs), ("policies", self.policies))
            if value
        ]

    def _criterion_problems(self, criterion: Criterion) -> list[tuple[Location, str]]:
        if isinstance(criterion, MetricCriterion):
            return self._metric_problems(criterion)
        if isinstance(criterion, ArtifactCriterion):
            known = {artifact.id for artifact in self.artifacts}
            ref, kind = criterion.artifact, "artifact"
        elif isinstance(criterion, ReflectionCriterion):
            known = {reflection.id for reflection in self.reflections}
            ref, kind = criterion.reflection, "reflection"
        else:
            known = {check.id for check in self.checks}
            ref, kind = criterion.check, "check"
        return [] if ref in known else [((kind,), f"unknown {kind} `{ref}` (known: {_known(known)})")]

    def _metric_problems(self, criterion: MetricCriterion) -> list[tuple[Location, str]]:
        if criterion.policies is not None:
            problems: list[tuple[Location, str]] = [
                (("policies", index), msg)
                for index, name in enumerate(criterion.policies)
                for msg in self._policy_problems([name])
            ]
        else:
            named = [criterion.policy] if criterion.policy else []
            problems = [(("policy",), msg) for msg in self._policy_problems(named)]
        suites = {suite.id: suite for suite in self.suites}
        for index, suite_id in enumerate(criterion.suite_ids):
            loc: Location = ("suite",) if criterion.suite is not None else ("suites", index)
            suite = suites.get(suite_id)
            if suite is None:
                problems.append((loc, f"unknown suite `{suite_id}` (known: {_known(suites)})"))
                continue
            task = suite.task or self.task
            allowed = METRIC_TASKS.get(criterion.metric)
            if task is not None and allowed is not None and task not in allowed:
                message = f"`{criterion.metric}` does not apply to suite `{suite_id}` (task `{task}`)"
                problems.append((("metric",), f"{message}; it is defined for {_known(allowed)}"))
            grouped = GROUP_TASKS.get(criterion.group_by or "")
            if task is not None and grouped is not None and task not in grouped:
                message = f"`group_by: {criterion.group_by}` needs task {_known(grouped)}, not `{task}`"
                problems.append((("group_by",), message))
        return problems

    def _policy_problems(self, names: Iterable[str]) -> list[str]:
        problems = []
        for name in names:
            if not self.policies:
                problems.append(f"policy `{name}` is named but the rubric lists no `policies`")
            elif name not in self.policies:
                problems.append(f"unknown policy `{name}` (known: {_known(self.policies)})")
        return problems

    def _comparison_problems(self, artifact: ComparisonArtifact) -> list[tuple[Location, str]]:
        problems: list[tuple[Location, str]] = [
            (("policies",), msg) for msg in self._policy_problems(artifact.policies)
        ]
        known = {suite.id for suite in self.suites}
        problems += [
            (("suites", i), f"unknown suite `{suite_id}` (known: {_known(known)})")
            for i, suite_id in enumerate(artifact.suites)
            if suite_id not in known
        ]
        problems += [
            (
                ("ablated_cameras", i),
                f"`{camera}` is not in the rubric's `policy_inputs`, so no policy reads it",
            )
            for i, camera in enumerate(artifact.ablated_cameras)
            if camera not in self.policy_inputs
        ]
        return problems
