# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The command learners run to measure their P1 kinematics: `uv run python tools/check_kinematics.py`.

It measures with `benchtop_lab.checkers.p1_kinematics`, prints the values and the rubric's Pass bars for
them (evaluated exactly as the grade will), writes `checks.json` and says what to run next (ADR-058).
"""

from __future__ import annotations

import argparse
import os
import shlex
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import CheckCriterion
from benchtop_grade.scoring import Submission, evaluate_criterion
from benchtop_grade.submission import write_checks
from benchtop_lab.checkers.p1_kinematics import CHECKER, FK_CONFIGURATIONS, IK_TARGETS, load_learner, measure
from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.doctor.report import is_unicode
from benchtop_lab.grade.present import print_criteria, print_measurement

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_grade.models import CriterionResult, Rubric
    from benchtop_lab.checkers import Measurement

__all__ = ["check_criteria", "main"]


def check_criteria(rubric: Rubric, measurement: Measurement) -> list[CriterionResult]:
    """Evaluate the rubric's `check` criteria on a measurement, exactly as the grade will.

    Args:
        rubric: P1's rubric.
        measurement: What the checker measured.

    Returns:
        One result per `check` criterion, in the rubric's order.
    """
    submission = Submission(checks=measurement.values, check_notes=measurement.notes)
    return [
        evaluate_criterion(level, criterion, rubric, [], submission)
        for level, criterion in rubric.grades.by_level()
        if isinstance(criterion, CheckCriterion)
    ]


def main(project: Path, argv: Sequence[str] | None = None, *, console: Console | None = None) -> int:
    """Measure a learner's `fk()` and `ik()`, show them against the rubric and write `checks.json`.

    `projects/p1_kinematics/tools/check_kinematics.py` calls this with its project folder.

    Args:
        project: P1's project folder (it holds `rubric.yaml`; paths in `argv` are relative to the
            working directory).
        argv: Command-line arguments (`--package-dir`, `--out`); `sys.argv[1:]` when omitted.
        console: Where to print; a themed console honouring `NO_COLOR` when omitted.

    Returns:
        0 when every check has a value, 1 when one could not be measured or the package does not load.
    """
    parser = argparse.ArgumentParser(
        prog="tools/check_kinematics.py",
        description="Measure your P1 fk() and ik() against MuJoCo and write checks.json.",
    )
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=None,
        help="the folder that holds your package p1/ (default: the project's starter)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write the values (default: the project's checks.json, which the grade reads)",
    )
    args = parser.parse_args(argv)
    package_dir: Path = args.package_dir or project / "starter"
    checks_file: Path = args.out or project / "checks.json"
    rerun = ["uv", "run", "python", _shown(project / CHECKER)]  # works from any folder
    rerun += ["--package-dir", _shown(package_dir)] if args.package_dir else []
    rerun += ["--out", _shown(checks_file)] if args.out else []
    out = console or make_console()
    rubric = load_rubric(project / "rubric.yaml")
    try:
        learner = load_learner(package_dir, rerun=shlex.join(rerun))
    except BenchtopError as error:
        write_checks({}, checks_file)  # an old value must never be graded as this code's
        glyph = STATUS_GLYPHS["error"] if is_unicode(out) else "x"
        out.print(f"[error]{glyph} {escape(error.what)}[/error]")
        out.print(f"[muted]Likely cause:[/muted] {escape(error.cause)}")
        out.print("[muted]Next step:[/muted]")
        out.print(escape(error.fix), soft_wrap=True)
        out.print(f"[muted]Wrote:[/muted] {escape(_shown(checks_file))} (no checks)")
        return 1
    out.print(f"[accent]P1 kinematics checker[/accent] · {escape(_shown(package_dir))}/p1 against MuJoCo")
    out.print(
        f"[muted]fk() on {FK_CONFIGURATIONS:,} configurations, ik() on {IK_TARGETS} targets from the home "
        "pose; this takes a few seconds to a minute.[/muted]"
    )
    write_checks({}, checks_file)  # if measuring crashes or is interrupted, no old value survives
    with out.status("Measuring\N{HORIZONTAL ELLIPSIS}") if out.is_terminal else nullcontext():
        measurement = measure(learner)
    print_measurement(out, measurement, rubric, heading="Measured from your code")
    print_criteria(out, check_criteria(rubric, measurement), heading="Pass bars for your kinematics")
    write_checks(measurement.values, checks_file)
    out.print()
    out.print(f"[muted]Wrote:[/muted] {escape(_shown(checks_file))} ({len(measurement.values)} of 3 checks)")
    if len(measurement.values) < len(measurement.checks):
        out.print("[muted]Next:[/muted]  fix what the table says, then rerun:")
        out.print(escape(shlex.join(rerun)), soft_wrap=True)
        return 1
    grade = ["benchtop", "grade", _shown(project / "rubric.yaml"), "-p", "p1.expert:PickLiftFSM"]
    grade += ["--out", _shown(project / "outputs" / "grade")]
    if checks_file.resolve().parent != project.resolve():
        grade += ["--submission", _shown(checks_file.parent)]
    out.print("[muted]Next:[/muted]  grade your expert (chapter 6):")
    command = f"PYTHONPATH={shlex.quote(_shown(package_dir))} uv run {shlex.join(grade)}"
    out.print(escape(command), soft_wrap=True)
    return 0


def _shown(path: Path) -> str:
    """`path` relative to the working directory when it is inside it (as a learner would type it)."""
    absolute = path.resolve()
    try:
        return os.path.relpath(absolute) if absolute.is_relative_to(Path.cwd()) else str(absolute)
    except ValueError:  # pragma: no cover  (another drive on Windows)
        return str(absolute)
