# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop report`: write `report.md` and `report.html` for a `results.json` (PLAN §7.3).

`benchtop grade` already writes both beside `results.json`; this command rebuilds them, for example after
the learner edits `reflections.md`, for a results file someone shared, or into another folder. The work is
done by `benchtop_grade.report.write_reports`, imported when the command runs so `benchtop --help` stays fast.
"""

from __future__ import annotations

from pathlib import Path  # noqa: TC003 (Typer reads the annotations at runtime)
from typing import TYPE_CHECKING, Annotated

import typer
from rich.markup import escape

from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.grade.commands import fail

if TYPE_CHECKING:
    from rich.console import Console

__all__ = ["report"]


def _results_file(path: Path) -> Path:
    from benchtop_grade.grading import RESULTS_FILE  # noqa: PLC0415

    candidate = path / RESULTS_FILE if path.is_dir() else path
    if not candidate.is_file():
        fail(
            f"No results file at {candidate}.",
            cause="benchtop report reads the results.json that benchtop grade writes in its run folder.",
            fix="Pass the run folder or its results.json, for example: "
            "benchtop report outputs/benchtop/grade/p3_first_policy",
            code=2,
        )
    return candidate


def _rubric(project: str, given: Path | None, console: Console) -> Path | None:
    """The rubric to show prompts from: `--rubric`, else the project's own, else none (with a note)."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_grade.grading import find_rubric  # noqa: PLC0415

    if given is not None:
        return find_rubric(given)
    try:
        return find_rubric(project)
    except BenchtopError:
        console.print(
            f"[muted]The rubric of {escape(project)} was not found here, so the report shows rubric ids "
            "instead of its title and reflection prompts; pass --rubric to add them.[/muted]",
            soft_wrap=True,
        )
        return None


def report(
    results: Annotated[
        Path,
        typer.Argument(
            help="A grading run folder, or its results.json.", show_default=False, metavar="RESULTS"
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            help="Folder for report.md and report.html. Default: beside results.json.", show_default=False
        ),
    ] = None,
    submission: Annotated[
        Path | None,
        typer.Option(
            help="Folder with the reflections.md whose answers the report quotes. "
            "Default: the project folder.",
            show_default=False,
        ),
    ] = None,
    rubric: Annotated[
        Path | None,
        typer.Option(
            help="The project's rubric.yaml (or project name), for its title and reflection prompts.",
            show_default=False,
        ),
    ] = None,
) -> None:
    """Write the report cards (report.md and a self-contained report.html) for a grading run.

    benchtop grade writes them; rerun after editing reflections.md or for a shared results.json.

    Exit status: 0 when written, 1 or 2 otherwise.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_grade.documents import load_results  # noqa: PLC0415
    from benchtop_grade.report import write_reports  # noqa: PLC0415

    console = make_console()
    try:
        path = _results_file(results)
        loaded = load_results(path)
        rubric_path = _rubric(loaded.project, rubric, console)
        folder = submission or (rubric_path.parent if rubric_path else None)
        if submission is not None and not submission.is_dir():
            fail(
                f"No submission folder at {submission}.",
                cause="--submission names the folder that holds reflections.md.",
                fix="Pass an existing folder, or drop --submission to use the project folder.",
                code=2,
            )
        files = write_reports(loaded, path, out_dir=out, rubric_path=rubric_path, submission=folder)
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix)
    for note in files.notes:
        console.print(
            f"[warning]{STATUS_GLYPHS['warning']} {escape(note.replace('`', ''))}[/warning]", soft_wrap=True
        )
    console.print(f"[success]{STATUS_GLYPHS['success']}[/success] Report cards written.")
    console.print(f"[muted]HTML:[/muted]     {escape(str(files.html))}", soft_wrap=True)
    console.print(f"[muted]Markdown:[/muted] {escape(str(files.markdown))}", soft_wrap=True)
