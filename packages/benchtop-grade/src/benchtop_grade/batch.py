# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop grade PROJECT --batch SUBMISSIONS`: grade many students' work for an instructor (PLAN §7.6).

Each folder in `SUBMISSIONS` is one student's submission folder (`benchtop_grade.submission`): the graded
checkpoint in `policy/` (or `policies/<name>/` when the rubric names several policies), plus the artifacts,
`reflections.md` and `checks.json` the rubric asks for. Each is graded on its own into `OUT/<folder name>/`,
and `OUT/grades.csv` lists every grade. A checks-only rubric (P0, ADR-052) needs no checkpoint; when the
project has a checker (`measure`), the check values are measured from each submission's files and written to
`OUT/<folder name>/checks.json` instead of being read from the submission's own `checks.json`.

Submissions are untrusted, so batch grading narrows what it loads to LeRobot checkpoints, whose weights are
safetensors and whose processor files may only name LeRobot's registered steps. A submission that contains a
file only `pickle` can load (`.pt`, `.pth`, `.bin`, `.pkl`, ...), a symbolic link that leaves its folder, or a
`module:object` policy is refused, and nothing is downloaded. The grader never writes inside `SUBMISSIONS`, so
it can be mounted read-only. Loading a model still runs PyTorch and LeRobot on student data, so the Docker
image (`docker/grader/Dockerfile`) is the real boundary: no network and a read-only root file system. One
submission's failure is recorded in its row and the batch goes on.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

from benchtop_core.errors import BenchtopError
from benchtop_grade.grading import GradeOptions, grade, require_checks_only_options
from benchtop_grade.models import DEFAULT_POLICY
from benchtop_grade.policy_spec import load_policy
from benchtop_grade.submission import CHECKS_FILE, find_pickles, read_submission, write_checks

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_grade.models import AchievedLevel, Rubric

__all__ = [
    "SUMMARY_FILE",
    "BatchEntry",
    "Measure",
    "MeasuredChecks",
    "find_submissions",
    "grade_batch",
    "submission_policies",
    "write_summary",
]

SUMMARY_FILE: Final = "grades.csv"


class MeasuredChecks(Protocol):
    """What a project's checker measured from one submission (`benchtop_lab.checkers.Measurement` is one)."""

    @property
    def values(self) -> Mapping[str, float]:
        """Check id → value, for the checks that could be measured (what `checks.json` holds)."""
        ...

    @property
    def notes(self) -> Mapping[str, str]:
        """Check id → where its value came from, or why it has none and how to produce it."""
        ...


Measure = Callable[[Path], MeasuredChecks]
"""A project's checker: a submission folder → its measured checks (ids of the rubric's `checks`)."""


@dataclass(frozen=True)
class BatchEntry:
    """The outcome of one submission.

    Attributes:
        name: The submission's folder name.
        level: The grade earned, or `None` when the submission could not be graded.
        official: Whether the run was official (`None` when not graded).
        results: Path of its `results.json`, when graded.
        error: Why it could not be graded, when it could not.
    """

    name: str
    level: AchievedLevel | None = None
    official: bool | None = None
    results: Path | None = None
    error: str | None = None


def find_submissions(folder: Path) -> list[Path]:
    """The submission folders in `folder`, sorted by name; hidden folders are skipped.

    A symbolic link to a folder is listed too, so its row in `grades.csv` says it was refused.

    Raises:
        BenchtopError: If `folder` is not a folder or holds no submission.
    """
    if not folder.is_dir():
        raise BenchtopError(
            f"--batch {folder} is not a folder.",
            cause="Batch grading reads one submission folder per student from it.",
            fix="Pass the folder that holds the submissions, for example --batch submissions/.",
        )
    found = sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not found:
        raise BenchtopError(
            f"{folder} holds no submission folders.",
            cause="Each student's work goes in its own folder, for example submissions/ada/policy/.",
            fix="Put one folder per submission in it, then rerun.",
        )
    return found


def submission_policies(folder: Path, rubric: Rubric) -> dict[str, str]:
    """Where a submission keeps each policy: `policy/`, or `policies/<name>/` for a rubric with names.

    Returns:
        Policy name → path, in the rubric's order.

    Raises:
        BenchtopError: If a policy folder is missing.
    """
    if not rubric.policies:
        paths = {DEFAULT_POLICY: folder / "policy"}
    else:
        paths = {name: folder / "policies" / name for name in rubric.policies}
    if missing := [
        path.relative_to(folder).as_posix() for path in paths.values() if not _is_checkpoint(path)
    ]:
        raise BenchtopError(
            f"Submission {folder.name} has no checkpoint at {', '.join(f'{m}/' for m in missing)}.",
            cause="Batch grading loads each policy from a fixed folder that holds config.json.",
            fix=f"Put the folder lerobot-train writes (pretrained_model/) at {missing[0]}/.",
        )
    return {name: str(path) for name, path in paths.items()}


def _is_checkpoint(path: Path) -> bool:
    return (path / "config.json").is_file() or (path / "pretrained_model" / "config.json").is_file()


def _refuse_unsafe(folder: Path) -> None:
    if folder.is_symlink():
        raise BenchtopError(
            f"Submission {folder.name} is a symbolic link, which batch grading refuses.",
            cause="A link can point at files outside the submissions folder.",
            fix="Copy the submission into the folder instead of linking it.",
        )
    if found := find_pickles(folder):
        shown = ", ".join(path.as_posix() for path in found[:5])
        more = f" and {len(found) - 5} more" if len(found) > 5 else ""  # noqa: PLR2004
        raise BenchtopError(
            f"Submission {folder.name} contains files batch grading refuses: {shown}{more}.",
            cause="Pickle files run code when loaded, and links out of the folder read other files.",
            fix="Submit safetensors checkpoints (pretrained_model/) and plain files only.",
        )


def _grade_one(
    folder: Path,
    *,
    rubric: Rubric,
    rubric_path: Path,
    out: Path,
    options: GradeOptions,
    device: str,
    console: Console | None,
    measure: Measure | None,
) -> BatchEntry:
    _refuse_unsafe(folder)
    policies = (
        [
            load_policy(name, target, rubric, base=folder, device=device, allow_code=False, allow_hub=False)
            for name, target in submission_policies(folder, rubric).items()
        ]
        if rubric.grades_policy
        else []
    )
    submission = read_submission(folder, rubric, read_checks_file=measure is None)
    if measure is not None:
        measured = measure(folder)
        write_checks(measured.values, out / folder.name / CHECKS_FILE)
        submission = replace(submission, checks=measured.values, check_notes=measured.notes)
    outcome = grade(
        rubric,
        rubric_path,
        policies,
        submission,
        run_dir=out / folder.name,
        options=options,
        console=console,
    )
    results = outcome.results
    return BatchEntry(folder.name, results.grade.level, results.official, outcome.path)


def grade_batch(
    rubric: Rubric,
    rubric_path: Path,
    submissions: Path,
    out: Path,
    *,
    options: GradeOptions | None = None,
    device: str = "cpu",
    console: Console | None = None,
    on_start: Callable[[str, int, int], None] | None = None,
    measure: Measure | None = None,
) -> list[BatchEntry]:
    """Grade every submission in `submissions` into `out/<name>/` and write `out/grades.csv`.

    Args:
        rubric: The rubric.
        rubric_path: Its file.
        submissions: Folder of submission folders; only read.
        out: Folder for the run folders and `grades.csv`; must not be inside `submissions`.
        options: Suites, episodes, workers, videos and progress for every submission.
        device: Torch device for the checkpoints.
        console: Where suite progress goes.
        on_start: Called with `(name, index, total)` before each submission (1-based index).
        measure: The project's checker: measures the check values from a submission folder, which then
            replace the submission's own `checks.json` (and are written to `out/<name>/checks.json`).

    Returns:
        One entry per submission, sorted by name.

    Raises:
        BenchtopError: If the folders cannot be used. A submission's own problem is recorded in its entry.
        KeyboardInterrupt: If interrupted; rerunning resumes each submission where it stopped.
    """
    options = options or GradeOptions()
    require_checks_only_options(rubric, options)
    folders = find_submissions(submissions)
    if out.resolve().is_relative_to(submissions.resolve()):
        raise BenchtopError(
            f"The output folder {out} is inside the submissions folder {submissions}.",
            cause="Submissions are only read (they may be mounted read-only); outputs would look like one.",
            fix="Pass --out a folder outside it, for example --out grades/.",
        )
    entries = []
    for index, folder in enumerate(folders, start=1):
        if on_start is not None:
            on_start(folder.name, index, len(folders))
        try:
            entry = _grade_one(
                folder,
                rubric=rubric,
                rubric_path=rubric_path,
                out=out,
                options=options,
                device=device,
                console=console,
                measure=measure,
            )
        except BenchtopError as error:
            entry = BatchEntry(folder.name, error=f"{error.what} {error.fix}")
        except Exception as error:  # noqa: BLE001  (one submission's failure must not stop the batch)
            message = f"{type(error).__name__}: {error}".strip()
            fix = (
                f"Grade it alone to see the full error: benchtop grade {rubric.project} --submission {folder}"
            )
            entry = BatchEntry(folder.name, error=f"{message} {fix}")
        entries.append(entry)
        write_summary(entries, out)
    return entries


def _cell(value: str) -> str:
    """Keep a spreadsheet from reading a submission's name or error as a formula."""
    return f"'{value}" if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def write_summary(entries: list[BatchEntry], out: Path) -> Path:
    """Write `grades.csv`: submission, grade, official, results path (relative to `out`) and error.

    Returns:
        The file's path.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / SUMMARY_FILE
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["submission", "grade", "official", "results", "error"])
        for entry in entries:
            official = "" if entry.official is None else ("yes" if entry.official else "no (practice)")
            results = entry.results.relative_to(out).as_posix() if entry.results is not None else ""
            row = [entry.name, entry.level or "not graded", official, results, entry.error or ""]
            writer.writerow([_cell(value) for value in row])
    return path
