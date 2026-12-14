# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The official grade of a notebook-trained policy: the project's own rubric, in a hand-in folder.

A GPU notebook trains the policy where the GPU is, and the exam of a GPU project is too slow for a laptop,
so the notebook can also grade the hand-in (P6 chapter 6). It builds the folder the lesson's hand-in
describes inside the run folder, so it is downloaded with the run and nothing is written into the installed
copy of the repository:

    <run>/hand-in/<project>/
      rubric.yaml        the project's rubric, as committed
      reflections.md     the learner's answers
      outputs/<policy>/  the trained checkpoint
      outputs/benchtop/grade/<project>/   results.json and the report card, written by the grade

and runs `benchtop grade` there with the practice grade's device and camera renames. A dry run grades one
episode per suite at its own image size: a practice result (`official` false), never evidence.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.notebooks.recipes import DRY_RUN

if TYPE_CHECKING:
    from collections.abc import Iterable

    from benchtop_lab.notebooks.recipes import RunPlan

__all__ = [
    "CLONE",
    "OfficialGrade",
    "find_project",
    "has_answers",
    "plan_official_grade",
    "prepare_official_grade",
]

CLONE: Final = Path(tempfile.gettempdir()) / "benchtop-lab"
"""Where a hosted notebook's first cell clones the repository."""
_IMAGE_SIZE: Final = re.compile(r"^image_size: .*$", re.M)
_COMMENT: Final = re.compile(r"<!--.*?-->", re.S)
_HEADING: Final = re.compile(r"^#{1,6} .*$", re.M)
_WORD: Final = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class OfficialGrade:
    """The hand-in folder of one notebook run and the command that grades it.

    Attributes:
        source: The project folder of the repository the notebook installed from (its rubric is copied).
        folder: The hand-in folder, `<run>/hand-in/<project>`.
        policy: The policy id the rubric grades (P6's `smolvla`).
        checkpoint: Where the trained checkpoint is copied, `outputs/<policy>` in the hand-in folder.
        report: The grade's run folder: `results.json`, `report.md` and `report.html`.
        command: The `benchtop grade` command (arguments after the interpreter).
    """

    source: Path
    folder: Path
    policy: str
    checkpoint: Path
    report: Path
    command: tuple[str, ...]


def find_project(project: str, *, roots: Iterable[Path] | None = None) -> Path:
    """The folder of `project` in the repository the notebook installed from.

    Args:
        project: The project id (`p6_language_in_the_loop`).
        roots: Repository folders to look in, in order. Default: every folder above this module (an
            editable install in a clone of the repository), then a hosted notebook's clone, which a stale
            temporary clone must not shadow.

    Raises:
        BenchtopError: If no candidate holds `projects/<project>/rubric.yaml`.
    """
    candidates = list(roots) if roots is not None else [*Path(__file__).resolve().parents, CLONE]
    for root in candidates:
        folder = root / "projects" / project
        if (folder / "rubric.yaml").is_file():
            return folder
    raise BenchtopError(
        f"The project {project} was not found next to this Benchtop Lab.",
        cause="Benchtop Lab was installed from a wheel, not from a clone of the repository, so the "
        "project's rubric is not on this machine.",
        fix=f"Run the notebook's first cell on Kaggle or Colab (it clones the repository into {CLONE}), or "
        "run the notebook from a clone: uv run python tools/notebooks.py run <recipe>.",
    )


def has_answers(reflections: str) -> bool:
    """Whether `reflections` holds any answer: words outside headings and HTML comments."""
    return bool(_WORD.search(_HEADING.sub("", _COMMENT.sub("", reflections))))


def plan_official_grade(plan: RunPlan, *, source: Path, policy: str) -> OfficialGrade:
    """The official grade of `plan`'s checkpoint as `policy`, from the project folder `source`.

    The command is the practice grade's (same device, camera renames and, in a dry run, episode count and
    videos) on the hand-in folder's rubric, with the checkpoint as `policy`.

    Args:
        plan: The notebook run whose checkpoint is handed in.
        source: The project folder holding the rubric (`find_project`).
        policy: The policy id the rubric grades.

    Returns:
        The hand-in folder's paths and the grade command; nothing is written.
    """
    project = plan.recipe.project
    folder = plan.root / "hand-in" / project
    checkpoint = folder / "outputs" / policy
    report = folder / "outputs" / "benchtop" / "grade" / project
    practice = list(plan.grade)
    flags: list[str] = []
    for flag in ("--device", "--rename-map", "--episodes"):
        if flag in practice:
            flags += [flag, practice[practice.index(flag) + 1]]
    if "--no-videos" in practice:
        flags.append("--no-videos")
    command = (
        "-m", "benchtop_lab", "grade", str(folder),
        "--policy", f"{policy}={checkpoint}",
        "--out", str(report),
        *flags,
    )  # fmt: skip
    return OfficialGrade(
        source=source, folder=folder, policy=policy, checkpoint=checkpoint, report=report, command=command
    )


def _sizes(folder: Path) -> dict[str, int]:
    return {
        p.relative_to(folder).as_posix(): p.stat().st_size for p in sorted(folder.rglob("*")) if p.is_file()
    }


def _same_files(a: Path, b: Path) -> bool:
    """Whether two folders hold the same files with the same bytes (sizes first, then SHA-256 in chunks)."""
    sizes = _sizes(a)
    if sizes != _sizes(b):
        return False
    for name in sizes:
        with (a / name).open("rb") as first, (b / name).open("rb") as second:
            if (
                hashlib.file_digest(first, "sha256").digest()
                != hashlib.file_digest(second, "sha256").digest()
            ):
                return False
    return True


def prepare_official_grade(grade: OfficialGrade, plan: RunPlan, *, reflections: str) -> None:
    """Fill the hand-in folder: the rubric, `reflections.md` and a copy of the trained checkpoint.

    Run again for the same checkpoint, it only writes the new reflections, so the grade reuses its finished
    episodes and scores again. A dry run's rubric grades at the dry run's image size (the checkpoint was
    trained on it).

    Raises:
        BenchtopError: If the training step left no checkpoint, or the hand-in holds a different checkpoint
            (the policy was trained again in the same run folder).
    """
    if not (plan.checkpoint / "config.json").is_file():
        raise BenchtopError(
            f"There is no trained checkpoint at {plan.checkpoint}.",
            cause="the training step did not finish, or this cell ran before it.",
            fix="Run the cells from the top (section 6 trains the policy), then this one.",
        )
    partial = grade.checkpoint.with_name(f".{grade.checkpoint.name}.partial")
    if grade.checkpoint.exists():
        if not _same_files(grade.checkpoint, plan.checkpoint):
            raise BenchtopError(
                f"{grade.folder} holds a hand-in of a different checkpoint.",
                cause="the policy was trained again after the last official grade: its episodes are stale.",
                fix="Delete the old hand-in and grade again: "
                f"import shutil; shutil.rmtree({str(grade.folder)!r})",
            )
        (grade.folder / "reflections.md").write_text(reflections, encoding="utf-8")
        return
    grade.folder.mkdir(parents=True, exist_ok=True)
    rubric = (grade.source / "rubric.yaml").read_text(encoding="utf-8")
    if plan.dry_run and DRY_RUN.image_size is not None:
        height, width = DRY_RUN.image_size
        rubric, found = _IMAGE_SIZE.subn(f"image_size: [{height}, {width}]", rubric, count=1)
        if found != 1:
            raise BenchtopError(
                f"The dry run could not set the image size in {grade.source / 'rubric.yaml'}.",
                cause="the rubric has no one-line `image_size: [h, w]`, so the checkpoint trained at "
                f"{height} pixels would be graded at another size.",
                fix="Write the rubric's image size on one line, as `image_size: [128, 128]`.",
            )
    (grade.folder / "rubric.yaml").write_text(rubric, encoding="utf-8")
    (grade.folder / "reflections.md").write_text(reflections, encoding="utf-8")
    shutil.rmtree(partial, ignore_errors=True)  # an earlier copy that was cut off
    shutil.copytree(plan.checkpoint, partial)
    partial.rename(grade.checkpoint)  # only a complete copy is ever a hand-in
