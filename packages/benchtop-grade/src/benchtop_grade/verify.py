# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop grade --verify results.json`: check that a recorded grade still stands (PLAN §7.7).

Verification has two parts.

1. **Static checks**, with no episode run: the task versions it ran at against this install (an older one is
   *stale*, ARCHITECTURE §5.4), the rubric file against its recorded SHA-256, the exam salt and every suite's
   seed list against the seeds that salt derives, `seed_list_sha256`, each checkpoint's weights against
   `checkpoint_sha256`, and every metric criterion re-evaluated from the recorded episodes.
2. **Re-runs**: a random sample of each suite's recorded seeds (`sample` per suite, drawn with a
   `numpy.random.Generator` from `seed`) is run again with the same policy, and each outcome is compared with
   the record.

On the platform that recorded the run (same OS, machine architecture and MuJoCo version) episodes are
deterministic, so every re-run must match its record exactly: success, steps, furthest stage, failure
category, the instruction and the objects in the box. Across platforms, floating-point differences in contact
physics can move an episode by a step or, rarely, flip it, so only success and the instruction are compared,
and up to `max(1, round(10% of the re-runs))` success flips are tolerated (ADR-036). The instruction is drawn
from the seed, not from the physics, so a different instruction is never tolerated (ADR-060).
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import file_sha256
from benchtop_grade.episode import suite_seeds
from benchtop_grade.grading import env_config_for, seed_list_sha256, task_versions
from benchtop_grade.models import MetricCriterion, Suite, achieved_level
from benchtop_grade.runner import SuiteRunner
from benchtop_grade.scoring import Submission, evaluate_criterion

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from rich.console import Console

    from benchtop_grade.models import EpisodeRecord, Results, Rubric, SuiteResult
    from benchtop_grade.policy_spec import GradedPolicy

__all__ = [
    "CROSS_PLATFORM_FLIP_SHARE",
    "EpisodeCheck",
    "Finding",
    "VerifyReport",
    "policy_targets",
    "rerun_sample",
    "same_platform",
    "static_findings",
    "verify",
]

CROSS_PLATFORM_FLIP_SHARE: Final = 0.10
"""Share of re-run episodes whose success may differ from the record when the platform differs."""

FindingKind = Literal["stale", "changed", "mismatch"]


@dataclass(frozen=True)
class Finding:
    """One reason the recorded grade may not stand.

    Attributes:
        kind: `stale` (recorded with an older task version), `changed` (the rubric, salt or checkpoint is not
            the one recorded) or `mismatch` (the file disagrees with itself or with a re-run).
        message: One plain sentence.
    """

    kind: FindingKind
    message: str


@dataclass(frozen=True)
class EpisodeCheck:
    """One re-run episode next to its record.

    Attributes:
        policy: The policy.
        suite_id: The suite.
        recorded: The episode in `results.json`.
        rerun: The same seed run again.
        differences: Fields that differ (`success`, `steps`, `stage_reached`, `failure_category`,
            `instruction`, `objects_in_box`).
    """

    policy: str
    suite_id: str
    recorded: EpisodeRecord
    rerun: EpisodeRecord
    differences: tuple[str, ...]


@dataclass(frozen=True)
class VerifyReport:
    """What verification found.

    Attributes:
        findings: Static problems and re-run mismatches beyond the tolerance.
        checks: Every re-run episode.
        same_platform: Whether this machine matches the one that recorded the run.
        tolerance: How many success flips the re-runs may have (0 on the same platform).
    """

    findings: list[Finding] = field(default_factory=list)
    checks: list[EpisodeCheck] = field(default_factory=list)
    same_platform: bool = True
    tolerance: int = 0

    @property
    def verified(self) -> bool:
        """Whether the recorded grade stands: no finding at all."""
        return not self.findings

    @property
    def stale(self) -> bool:
        """Whether a task changed since the run, so the grade must be redone rather than trusted."""
        return any(finding.kind == "stale" for finding in self.findings)


def same_platform(results: Results) -> bool:
    """Whether this machine has the OS, architecture and MuJoCo version that recorded `results`."""
    import mujoco  # noqa: PLC0415

    recorded = results.fingerprint
    mujoco_then = recorded.packages.get("mujoco")
    return (
        recorded.os == platform.system()
        and recorded.machine == platform.machine()
        and (mujoco_then is None or mujoco_then == mujoco.__version__)
    )


def _task_findings(results: Results) -> list[Finding]:
    findings = []
    current = task_versions(list(results.task_versions))
    for task, recorded in sorted(results.task_versions.items()):
        now = current[task]
        if recorded < now:
            message = (
                f"`{task}` ran at task_version {recorded}; this install has {now}, so the grade is stale"
            )
            findings.append(Finding("stale", message))
        elif recorded > now:
            message = (
                f"`{task}` ran at task_version {recorded}, newer than this install's {now}; upgrade first"
            )
            findings.append(Finding("changed", message))
    return findings


def _seed_findings(results: Results) -> list[Finding]:
    findings = []
    for policy in results.policies:
        for suite in policy.suites:
            expected = suite_seeds(suite.split, suite.task, suite.n, results.exam_salt)
            if [episode.seed for episode in suite.episodes] != expected:
                message = (
                    f"`{policy.id}` on `{suite.suite_id}` did not run the {suite.split} seeds of salt "
                    f"{results.exam_salt!r}"
                )
                findings.append(Finding("mismatch", message))
    if seed_list_sha256(results.primary_suites) != results.seed_list_sha256:
        findings.append(Finding("mismatch", "seed_list_sha256 does not match the recorded seeds"))
    return findings


def _grade_findings(results: Results, rubric: Rubric, *, same_rubric: bool) -> list[Finding]:
    findings = []
    stored = results.grade.criteria
    if same_rubric and [(c.level, c.criterion) for c in stored] != list(rubric.grades.by_level()):
        message = (
            f"results.json lists {len(stored)} criteria that are not the rubric's "
            f"{sum(1 for _ in rubric.grades.by_level())} (a criterion was added, removed or edited)"
        )
        findings.append(Finding("mismatch", message))
    combined = []
    for result in stored:
        if not isinstance(result.criterion, MetricCriterion):
            combined.append(result)
            continue
        again = evaluate_criterion(result.level, result.criterion, rubric, results.policies, Submission())
        combined.append(again)
        if again.met != result.met:
            message = (
                f"a {result.level} criterion is recorded as {'met' if result.met else 'not met'}, but the "
                f"recorded episodes give: {again.detail}"
            )
            findings.append(Finding("mismatch", message))
    level = achieved_level(combined)
    if not findings and level != results.grade.level:  # pragma: no cover  (Grade validates its own level)
        findings.append(Finding("mismatch", f"the criteria earn {level}, not {results.grade.level}"))
    return findings


def static_findings(
    results: Results, rubric: Rubric, rubric_path: Path, policies: Sequence[GradedPolicy] = ()
) -> list[Finding]:
    """Everything that can be checked without running an episode (module docstring, part 1).

    Args:
        results: The recorded results.
        rubric: The project's current rubric.
        rubric_path: Its file.
        policies: Policies rebuilt for the re-runs, to compare checkpoint weights. Optional.

    Returns:
        The findings, stale tasks first.
    """
    findings = _task_findings(results)
    if results.project != rubric.project:
        message = f"results.json is for project `{results.project}`, not `{rubric.project}`"
        return [*findings, Finding("mismatch", message)]
    same_rubric = file_sha256(rubric_path) == results.rubric_sha256
    if not same_rubric:
        findings.append(Finding("changed", f"{rubric_path.name} changed since this run; regrade with it"))
    if results.exam_salt != rubric.salt:
        message = f"the run used exam salt {results.exam_salt!r}; the rubric now uses {rubric.salt!r}"
        findings.append(Finding("changed", message))
    findings += _seed_findings(results)
    findings += _grade_findings(results, rubric, same_rubric=same_rubric)
    for policy in policies:
        record = results.policy(policy.name)
        recorded = record.checkpoint_sha256 if record is not None else None
        if recorded is not None and policy.checkpoint_sha256 not in (None, recorded):
            message = f"`{policy.name}`'s weights are not the ones graded (model.safetensors SHA-256 differs)"
            findings.append(Finding("changed", message))
    return findings


def policy_targets(results: Results, base: Path) -> dict[str, str]:
    """What to load to re-run each recorded policy: its ref, found under `base` when it is a relative path.

    Args:
        results: The recorded results.
        base: The submission folder refs are relative to.

    Returns:
        Policy name → `--policy` target.
    """
    targets = {}
    for policy in results.policies:
        if policy.kind == "expert":
            targets[policy.id] = "expert"
            continue
        local = base / policy.ref
        targets[policy.id] = str(local) if policy.kind != "callable" and local.exists() else policy.ref
    return targets


_EXACT_FIELDS: Final = (
    "success",
    "steps",
    "stage_reached",
    "failure_category",
    "instruction",
    "objects_in_box",
)
_CROSS_PLATFORM_FIELDS: Final = ("success", "instruction")


def _field(record: EpisodeRecord, name: str) -> object:
    return record.metrics.objects_in_box if name == "objects_in_box" else getattr(record, name)


def _differences(recorded: EpisodeRecord, rerun: EpisodeRecord, *, exact: bool) -> tuple[str, ...]:
    # The instruction is deterministic (the seed draws it), so a re-run in another wording set always differs.
    # A record from before `objects_in_box` existed (None) has nothing to compare it with.
    fields = _EXACT_FIELDS if exact else _CROSS_PLATFORM_FIELDS
    return tuple(
        name
        for name in fields
        if _field(recorded, name) != _field(rerun, name)
        and not (name == "objects_in_box" and recorded.metrics.objects_in_box is None)
    )


def _mismatches(checks: Sequence[EpisodeCheck], *, exact: bool) -> tuple[int, list[EpisodeCheck]]:
    """The re-runs that break the grade, and how many success flips are tolerated.

    On the same platform nothing is tolerated. Across platforms up to `max(1, round(10% of the re-runs))`
    episodes may differ in success alone; any other difference (the instruction does not depend on the
    physics) is always a mismatch.
    """
    differing = [check for check in checks if check.differences]
    if exact:
        return 0, differing
    tolerance = max(1, round(CROSS_PLATFORM_FLIP_SHARE * len(checks)))
    flips = [check for check in differing if check.differences == ("success",)]
    if len(flips) <= tolerance:
        return tolerance, [check for check in differing if check.differences != ("success",)]
    return tolerance, differing


def _suite_of(result: SuiteResult) -> Suite:
    return Suite(
        id=result.suite_id,
        task=result.task,
        split=result.split,
        episodes=result.n,
        perturbation=result.perturbation,
        region=result.region,
        instructions=result.instructions,
    )


def rerun_sample(
    results: Results,
    rubric: Rubric,
    policies: Mapping[str, GradedPolicy],
    *,
    sample: int,
    seed: int = 0,
    exact: bool = True,
    workers: int | None = None,
    console: Console | None = None,
) -> list[EpisodeCheck]:
    """Re-run a random sample of each suite's recorded seeds and compare each outcome with its record.

    Args:
        results: The recorded results.
        rubric: The rubric, for the environment the policies observe.
        policies: The rebuilt policies, by name.
        sample: Seeds to re-run per suite (all of them when the suite is smaller).
        seed: Seed of the generator that draws the sample.
        exact: Compare every outcome field (same platform), or success and the instruction only.
        workers: Worker processes.
        console: Where progress goes (it stays quiet).

    Returns:
        One check per re-run episode, in policy, suite and seed-record order. Suites whose recorded seeds
        are not the salt's are skipped (the static checks report them).

    Raises:
        BenchtopError: If a recorded policy was not rebuilt.
    """
    rng = np.random.default_rng(seed)
    runner = SuiteRunner(
        results.exam_salt, env_config=env_config_for(rubric), workers=workers, console=console, progress=False
    )
    checks: list[EpisodeCheck] = []
    for record in results.policies:
        policy = policies.get(record.id)
        if policy is None:
            raise BenchtopError(
                f"Policy {record.id!r} of results.json was not loaded for the re-run.",
                cause="Every graded policy is re-run.",
                fix=f"Add --policy {record.id}=PATH.",
            )
        for suite in record.suites:
            if [e.seed for e in suite.episodes] != suite_seeds(
                suite.split, suite.task, suite.n, results.exam_salt
            ):
                continue  # reported by the static checks; the runner only runs the salt's own seeds
            count = min(sample, suite.n)
            picked = set(
                rng.choice(np.array([e.seed for e in suite.episodes]), size=count, replace=False).tolist()
            )
            seeds = [episode.seed for episode in suite.episodes if episode.seed in picked]
            run = runner.run(_suite_of(suite), policy.adapter, task=suite.task, seeds=seeds)
            reruns = {episode.seed: episode for episode in run.episodes}
            for episode in suite.episodes:
                if episode.seed in reruns:
                    again = reruns[episode.seed]
                    diff = _differences(episode, again, exact=exact)
                    checks.append(EpisodeCheck(record.id, suite.suite_id, episode, again, diff))
    return checks


def verify(
    results: Results,
    rubric: Rubric,
    rubric_path: Path,
    policies: Mapping[str, GradedPolicy],
    *,
    sample: int = 5,
    seed: int = 0,
    workers: int | None = None,
    console: Console | None = None,
) -> VerifyReport:
    """Verify a recorded run: static checks, then re-run a sample of episodes (module docstring).

    Re-runs are skipped when a task is stale or newer: the task itself changed, so the outcomes would not be
    expected to match.

    Args:
        results: The recorded results.
        rubric: The project's current rubric.
        rubric_path: Its file.
        policies: The rebuilt policies, by name.
        sample: Seeds to re-run per suite; 0 runs none.
        seed: Seed of the sample draw.
        workers: Worker processes for the re-runs.
        console: Where progress goes.

    Returns:
        The report; `report.verified` says whether the grade stands.
    """
    findings = static_findings(results, rubric, rubric_path, list(policies.values()))
    exact = same_platform(results)
    report = VerifyReport(findings=findings, same_platform=exact)
    if sample <= 0 or _task_findings(results):
        return report
    checks = rerun_sample(
        results, rubric, policies, sample=sample, seed=seed, exact=exact, workers=workers, console=console
    )
    tolerance, mismatched = _mismatches(checks, exact=exact)
    for check in mismatched:
        changes = ", ".join(
            f"{name} {_field(check.recorded, name)!r} → {_field(check.rerun, name)!r}"
            for name in check.differences
        )
        message = f"`{check.policy}` on `{check.suite_id}` seed {check.recorded.seed}: {changes}"
        findings.append(Finding("mismatch", message))
    return VerifyReport(findings=findings, checks=checks, same_platform=exact, tolerance=tolerance)
