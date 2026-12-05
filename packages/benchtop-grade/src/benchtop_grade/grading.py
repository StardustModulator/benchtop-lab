# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Grade a project: run every rubric suite for every policy, evaluate the criteria, write `results.json`.

`benchtop grade` calls [grade][benchtop_grade.grading.grade]; so does `--batch`, once per submission. A run
folder holds everything one grade produces, so it can be resumed, verified and shared:

```
<run folder>/
  results.json                                   # benchtop_grade.models.Results
  report.md, report.html                         # report cards (benchtop_grade.report)
  episodes/<policy>/<suite>-<key>.jsonl          # resume files (benchtop_grade.checkpoint)
  artifacts/videos/<policy>/<suite>/seed-N.mp4   # failures and sampled successes (+ .gif, .png)
```

The resume key is a hash of the policy's identity (its weights, code or recording) and device, the task
version and simulator version, the exam salt, the suite, the camera settings and whether episodes are filmed,
so changing any of them starts that suite over instead of resuming stale episodes.
Rerunning the same command after an interruption picks up where it stopped.

A run is *official* only when it runs every suite of the rubric with the rubric's episode counts. `--suites`
or `--episodes` make it a practice run: the grade is what those episodes would earn, reported as practice.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from rich.markup import escape

from benchtop_core.errors import BenchtopError
from benchtop_core.fingerprint import collect_fingerprint
from benchtop_grade import __version__
from benchtop_grade.adapters import LeRobotCheckpointAdapter
from benchtop_grade.documents import file_sha256, write_results
from benchtop_grade.models import PolicyRecord, Results, Rubric, Suite, SuiteResult, TaskName
from benchtop_grade.report import write_reports
from benchtop_grade.runner import SuiteRunner
from benchtop_grade.scoring import compare_policies, evaluate_grade
from benchtop_grade.video import VideoPlan
from benchtop_sim import __version__ as sim_version
from benchtop_sim.env import EnvConfig
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_grade.policy_spec import GradedPolicy
    from benchtop_grade.report import ReportFiles
    from benchtop_grade.scoring import Submission

__all__ = [
    "RESULTS_FILE",
    "GradeOptions",
    "GradeOutcome",
    "checkpoint_path",
    "env_config_for",
    "find_rubric",
    "grade",
    "require_checks_only_options",
    "seed_list_sha256",
    "select_suites",
    "task_versions",
]

RESULTS_FILE: Final = "results.json"
RUBRIC_FILE: Final = "rubric.yaml"
MAX_EPISODES: Final = 10_000
_CAMERAS: Final = ("front", "wrist")


@dataclass(frozen=True)
class GradeOptions:
    """How to run a grade.

    Attributes:
        suites: Run only these suites (a practice run). Empty runs every suite.
        episodes: Episodes per suite instead of the rubric's counts (a practice run).
        workers: Worker processes per suite; `None` uses the runner's default.
        videos: Film the episodes and keep failures and sampled successes (needs offscreen rendering).
        progress: Print suite progress.
    """

    suites: tuple[str, ...] = ()
    episodes: int | None = None
    workers: int | None = None
    videos: bool = False
    progress: bool = True


@dataclass(frozen=True)
class GradeOutcome:
    """What a grade produced.

    Attributes:
        results: The validated results.
        path: Where `results.json` was written.
        reports: The report cards written beside it (`report.md`, `report.html`).
    """

    results: Results
    path: Path
    reports: ReportFiles | None = None


def find_rubric(project: str | Path, root: Path | None = None) -> Path:
    """Find a project's `rubric.yaml`.

    `project` may be the rubric file, a project folder, or a project name under `<root>/projects/`: the full
    folder name (`p3_first_policy`) or its unique prefix (`p3`).

    Args:
        project: What the user typed.
        root: Folder that holds `projects/`; the working directory by default.

    Returns:
        The rubric path.

    Raises:
        BenchtopError: If no rubric, or more than one, matches.
    """
    path = Path(project).expanduser()
    if path.is_file():
        return path
    if (path / RUBRIC_FILE).is_file():
        return path / RUBRIC_FILE
    projects = (root or Path.cwd()) / "projects"
    text = str(project)
    found = sorted(
        folder / RUBRIC_FILE
        for folder in (projects.iterdir() if projects.is_dir() else ())
        if (folder.name == text or folder.name.startswith(f"{text}_")) and (folder / RUBRIC_FILE).is_file()
    )
    exact = [rubric for rubric in found if rubric.parent.name == text]
    if exact or len(found) == 1:
        return (exact or found)[0]
    if len(found) > 1:
        names = ", ".join(rubric.parent.name for rubric in found)
        raise BenchtopError(
            f"{text!r} matches several projects: {names}.",
            cause="A short name has to pick one project.",
            fix=f"Use the full name, for example `benchtop grade {found[0].parent.name}`.",
        )
    raise BenchtopError(
        f"There is no project {text!r}: no {RUBRIC_FILE} at that path or under {projects}.",
        cause="The name is misspelled, or the command runs outside the Benchtop Lab folder.",
        fix="Pass the project folder that holds rubric.yaml: `benchtop grade projects/p3_first_policy`.",
    )


def require_checks_only_options(rubric: Rubric, options: GradeOptions) -> None:
    """Refuse run options a checks-only rubric (no suites, ADR-052) has no use for.

    Raises:
        BenchtopError: If `--suites` or `--episodes` is set for a rubric with no suites.
    """
    if rubric.grades_policy or (not options.suites and options.episodes is None):
        return
    used = _practice_flags(options)
    raise BenchtopError(
        f"{rubric.project} grades no policy, so {used} has nothing to change.",
        cause="Its rubric has no exam suites: the grade comes from the files you hand in (its checks, "
        "artifacts and reflections), so there are no episodes to choose or count.",
        fix=f"Drop {used} and run `benchtop grade {rubric.project}`.",
    )


def _practice_flags(options: GradeOptions) -> str:
    flags = (["--suites"] if options.suites else []) + (
        ["--episodes"] if options.episodes is not None else []
    )
    return " and ".join(flags)


def select_suites(rubric: Rubric, suites: Sequence[str], episodes: int | None) -> tuple[list[Suite], bool]:
    """The suites a run uses, and whether the run is official.

    Args:
        rubric: The rubric.
        suites: Suite ids to run, in any order; empty means all of them.
        episodes: Episodes per suite instead of the rubric's counts, or `None`.

    Returns:
        The suites in rubric order, and `True` when they are the rubric's own suites and counts.

    Raises:
        BenchtopError: If a suite id is unknown or the episode count is out of range.
    """
    known = [suite.id for suite in rubric.suites]
    if unknown := [suite for suite in suites if suite not in known]:
        raise BenchtopError(
            f"The rubric of {rubric.project} has no suite {', '.join(map(repr, unknown))}.",
            cause=f"Its suites are {', '.join(known)}.",
            fix=f"Pass --suites with some of: {','.join(known)}.",
        )
    if episodes is not None and not 1 <= episodes <= MAX_EPISODES:
        raise BenchtopError(
            f"--episodes {episodes} is out of range.",
            cause=f"A suite runs between 1 and {MAX_EPISODES:,} episodes.",
            fix="Pass a smaller number, for example --episodes 20 for a quick practice run.",
        )
    chosen = [suite for suite in rubric.suites if not suites or suite.id in suites]
    if episodes is not None:
        chosen = [suite.model_copy(update={"episodes": episodes}) for suite in chosen]
    official = len(chosen) == len(rubric.suites) and all(
        suite.episodes == rubric.suite(suite.id).episodes for suite in chosen
    )
    return chosen, official


def env_config_for(rubric: Rubric) -> EnvConfig:
    """The environment a rubric grants its policies: its cameras, image size and object state."""
    return EnvConfig(
        cameras=tuple(camera for camera in _CAMERAS if camera in rubric.policy_inputs),
        image_size=rubric.image_size,
        environment_state="environment_state" in rubric.policy_inputs,
    )


def checkpoint_path(
    run_dir: Path,
    policy: GradedPolicy,
    suite: Suite,
    *,
    task: TaskName,
    salt: str,
    config: EnvConfig,
    videos: bool,
) -> Path:
    """The resume file of one policy on one suite (see the module docstring for the key).

    The key also holds the task's `task_version` and the simulator version, so episodes recorded before a
    task changed are never resumed into a grade that records the new version, and whether the run films
    episodes, so a filmed run never resumes episodes that have no video.
    """
    key = json.dumps(
        {
            "identity": policy.identity,
            "device": policy.config_summary.get("device"),
            "task_version": make_task(task).task_version,
            "sim_version": sim_version,
            "videos": videos,
            "salt": salt,
            "suite": suite.model_dump(mode="json"),
            "cameras": list(config.cameras),
            "image_size": list(config.image_size),
            "environment_state": config.environment_state,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return run_dir / "episodes" / policy.name / f"{suite.id}-{digest}.jsonl"


def seed_list_sha256(suites: Sequence[SuiteResult]) -> str:
    """SHA-256 of the seed lists: compact JSON `{"<suite id>": [seeds in record order], ...}`, keys sorted."""
    lists = {suite.suite_id: [episode.seed for episode in suite.episodes] for suite in suites}
    text = json.dumps(lists, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def task_versions(tasks: Sequence[TaskName]) -> dict[TaskName, int]:
    """The current `task_version` of each task."""
    return {task: int(make_task(task).task_version) for task in sorted(set(tasks))}


def _run_policy(
    runner: SuiteRunner,
    rubric: Rubric,
    policy: GradedPolicy,
    suites: Sequence[Suite],
    *,
    run_dir: Path,
    videos: bool,
) -> PolicyRecord:
    results: list[SuiteResult] = []
    plan = VideoPlan(run_dir, folder=f"artifacts/videos/{policy.name}") if videos else None
    for suite in suites:
        task = rubric.task_of(suite)
        path = checkpoint_path(
            run_dir, policy, suite, task=task, salt=rubric.salt, config=runner.env_config, videos=videos
        )
        run = runner.run(suite, policy.adapter, task=task, checkpoint=path, videos=plan)
        if run.result is None:  # pragma: no cover  (no budget is passed, so a run ends complete or raises)
            raise BenchtopError(
                f"Suite {suite.id} stopped with {len(run.remaining)} episodes left.",
                cause="The run was cut short.",
                fix="Rerun the same command to resume it.",
            )
        results.append(run.result)
    kind, ref = policy.adapter.describe(rubric.task_of(suites[0]))
    return PolicyRecord(
        id=policy.name,
        kind=kind,
        ref=ref,
        checkpoint_sha256=policy.checkpoint_sha256,
        config_summary=policy.config_summary,
        suites=results,
    )


def grade(
    rubric: Rubric,
    rubric_path: Path,
    policies: Sequence[GradedPolicy],
    submission: Submission,
    *,
    run_dir: Path,
    options: GradeOptions | None = None,
    console: Console | None = None,
) -> GradeOutcome:
    """Run the rubric for every policy, grade the run, write `<run_dir>/results.json` and the report cards.

    A checks-only rubric (no suites, ADR-052) runs nothing: it takes no policies, and its grade comes from the
    submission's checks, artifacts and reflections alone; the results then list no policies.

    Args:
        rubric: The rubric.
        rubric_path: Its file, whose SHA-256 the results record.
        policies: The policies to grade, primary first (`benchtop_grade.policy_spec.load_policy`); none for
            a checks-only rubric.
        submission: Artifacts, reflections and checks (`benchtop_grade.submission.read_submission`).
        run_dir: The run folder (module docstring). Created if needed.
        options: Suites, episode override, workers, videos and progress.
        console: Where suite progress is printed.

    Returns:
        The results and the path they were written to.

    Raises:
        BenchtopError: If a suite cannot run or the results cannot be written (finished episodes stay in
            the resume files), or the policies or options do not fit the rubric.
        KeyboardInterrupt: If interrupted; rerunning the same command resumes.
    """
    options = options or GradeOptions()
    if not rubric.grades_policy:
        return _grade_checks_only(rubric, rubric_path, policies, submission, run_dir, options, console)
    if not policies:
        raise BenchtopError(
            "No policy to grade.", cause="The run was given no policies.", fix="Pass --policy NAME=PATH."
        )
    suites, official = select_suites(rubric, options.suites, options.episodes)
    runner = SuiteRunner(
        rubric.salt,
        env_config=env_config_for(rubric),
        workers=options.workers,
        console=console,
        progress=options.progress,
    )
    records = [
        _run_policy(runner, rubric, policy, suites, run_dir=run_dir, videos=options.videos)
        for policy in policies
    ]
    results = Results(
        project=rubric.project,
        rubric_sha256=file_sha256(rubric_path),
        created_at_utc=datetime.now(UTC),
        benchtop_version=__version__,
        sim_version=sim_version,
        task_versions=task_versions([suite.task for suite in records[0].suites]),
        exam_salt=rubric.salt,
        seed_list_sha256=seed_list_sha256(records[0].suites),
        official=official,
        fingerprint=collect_fingerprint(
            probe_torch=any(isinstance(policy.adapter, LeRobotCheckpointAdapter) for policy in policies)
        ),
        policies=records,
        comparisons=compare_policies(rubric, records),
        grade=evaluate_grade(rubric, records, submission),
    )
    path = run_dir / RESULTS_FILE
    write_results(results, path)
    reports = _write_reports(results, path, rubric, rubric_path, submission=submission, console=console)
    return GradeOutcome(results, path, reports)


def _grade_checks_only(  # noqa: PLR0917  (the arguments of `grade`)
    rubric: Rubric,
    rubric_path: Path,
    policies: Sequence[GradedPolicy],
    submission: Submission,
    run_dir: Path,
    options: GradeOptions,
    console: Console | None,
) -> GradeOutcome:
    """Grade a rubric with no suites from the submission alone (ADR-052)."""
    require_checks_only_options(rubric, options)
    if policies:
        raise BenchtopError(
            f"{rubric.project} grades no policy, but {len(policies)} "
            f"{'policy was' if len(policies) == 1 else 'policies were'} given.",
            cause="Its rubric has no exam suites: the grade comes from the files you hand in.",
            fix=f"Drop --policy and run `benchtop grade {rubric.project}`.",
        )
    results = Results(
        project=rubric.project,
        rubric_sha256=file_sha256(rubric_path),
        created_at_utc=datetime.now(UTC),
        benchtop_version=__version__,
        sim_version=sim_version,
        task_versions={},
        exam_salt=rubric.salt,
        seed_list_sha256=seed_list_sha256([]),
        official=True,
        fingerprint=collect_fingerprint(probe_torch=False),
        policies=[],
        grade=evaluate_grade(rubric, [], submission),
    )
    path = run_dir / RESULTS_FILE
    write_results(results, path)
    reports = _write_reports(results, path, rubric, rubric_path, submission=submission, console=console)
    return GradeOutcome(results, path, reports)


def _write_reports(
    results: Results,
    path: Path,
    rubric: Rubric,
    rubric_path: Path,
    *,
    submission: Submission,
    console: Console | None,
) -> ReportFiles | None:
    """Write the report cards; a failure here warns instead of losing a finished grade."""
    try:
        return write_reports(
            results, path, rubric=rubric, rubric_path=rubric_path, reflections=submission.reflections
        )
    except Exception as error:  # noqa: BLE001 (the grade is already saved; the report can be rebuilt)
        message = f"The grade is saved, but the report cards could not be written: {error}"
        fix = f"Rebuild them with: benchtop report {path.parent.as_posix()}"
        if console is not None:
            text = f"[warning]{escape(message)}[/warning]\n[muted]{escape(fix)}[/muted]"
            console.print(text, soft_wrap=True)
        return None
