# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop clinic list`, `generate` and `sheet` (PLAN §5.3 P7, ADR-043, ADR-059).

`list` prints the nine diagnoses a case can call for. `generate` writes a learner's six cases (from their
seed) as folders a learner can train on; nothing it prints says which case carries which fault. `sheet`
writes the empty diagnosis sheet a learner fills in and `benchtop grade` marks. The
simulator and LeRobot are imported when a command runs, so `benchtop --help` stays fast.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path  # noqa: TC003  (Typer reads the annotations at runtime)
from typing import TYPE_CHECKING, Annotated

import typer
from rich.markup import escape
from rich.status import Status
from rich.table import Table

from benchtop_lab.clinic.assign import CASES_PER_LEARNER, assign
from benchtop_lab.clinic.faults import FAULTS
from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.errors import fail

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_lab.clinic.assign import AssignedCase
    from benchtop_lab.clinic.write import WrittenCase

__all__ = ["clinic_app", "generate", "list_faults", "sheet"]

clinic_app = typer.Typer(
    name="clinic",
    help="The debugging clinic (P7): generate broken cases to diagnose and fix.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


@clinic_app.command("list")
def list_faults() -> None:
    """List the nine diagnoses a clinic case can call for; every case carries exactly one.

    Exit status: 0.
    """
    console = make_console()
    table = Table(header_style="accent", pad_edge=False, box=None)
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("Diagnosis", no_wrap=True)
    table.add_column("What it means", overflow="fold")
    for fault in FAULTS.values():
        table.add_row(str(fault.number), fault.id, fault.option)
    console.print(table)
    console.print(
        "[muted]Every case carries one of these. Cases come from your seed: "
        "benchtop clinic generate --seed N --out cases[/muted]",
        soft_wrap=True,
    )


@clinic_app.command()
def generate(  # noqa: PLR0917 (Typer passes CLI arguments and options as parameters)
    seed: Annotated[
        int,
        typer.Option(
            help="Your seed (an instructor gives each learner one); it decides your six cases.",
            min=0,
            max=2**63 - 1,
        ),
    ],
    out: Annotated[Path, typer.Option(help="Folder for the case folders (case-1 … case-6).")],
    episodes: Annotated[
        int, typer.Option(help="Demonstrations in each case's dataset.", min=10, max=500)
    ] = 50,
    vision: Annotated[
        bool,
        typer.Option(
            "--vision",
            help="Make one of the six the vision case (films a camera: needs offscreen OpenGL, slower).",
        ),
    ] = False,
    clean: Annotated[
        bool,
        typer.Option(
            "--clean",
            help="Instructors: write each case's clean variant (case-N-clean) to measure the baseline.",
            hidden=True,
        ),
    ] = False,
    cases: Annotated[
        list[str] | None,
        typer.Option(
            "--case", help="Generate only this case (repeatable), e.g. --case case-2.", show_default=False
        ),
    ] = None,
) -> None:
    """Write your six debugging-clinic cases: datasets with one fault each, and how they are deployed.

    The same seed always gives the same cases.
    Each folder holds BRIEF.md (start there), case.json and a LeRobot dataset.

    Exit status: 0 when every case was written, 2 otherwise.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415

    console = make_console()
    assigned = assign(seed, vision=vision)
    chosen = _chosen(assigned, cases)
    written: list[WrittenCase] = []
    for position, case in enumerate(chosen):
        try:
            written.append(_one(case, out, episodes=episodes, clean=clean, console=console))
        except BenchtopError as error:
            if written:
                _print_written(written, console, clean=clean)
            rest = " ".join(f"--case {c.label}" for c in chosen[position:])
            fail(error.what, cause=error.cause, fix=f"{error.fix} Then finish with: {rest}", code=2)
    _print_written(written, console, clean=clean)


@clinic_app.command()
def sheet(
    seed: Annotated[
        int,
        typer.Option(help="The seed you generated your cases with.", min=0, max=2**63 - 1),
    ],
    out: Annotated[Path, typer.Option(help="Where to write the sheet, e.g. outputs/diagnoses.yaml.")],
    vision: Annotated[bool, typer.Option("--vision", help="You generated your cases with --vision.")] = False,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing sheet.")] = False,
) -> None:
    """Write an empty diagnosis sheet for your six cases, to fill in as you diagnose them.

    For each case you name the fault (a number or id from `benchtop clinic list`), the evidence that
    pinned it and the fix. `benchtop grade .` marks it.

    Exit status: 0 when written, 2 when the file exists (use --force) or cannot be written.
    """
    from benchtop_lab.clinic.diagnosis import template  # noqa: PLC0415

    console = make_console()
    if out.exists() and not force:
        fail(
            f"{out} already exists; it may hold your answers.",
            cause="The sheet is written once, then you edit it.",
            fix=f"edit {out}, or write a fresh one with --force (your answers in it are lost).",
            code=2,
        )
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(template(seed, vision=vision), encoding="utf-8")
    except OSError as error:
        fail(
            f"Could not write {out}: {error.strerror or error}.",
            cause="The folder is read-only, or the path names a folder.",
            fix="choose another --out, e.g. outputs/diagnoses.yaml in the P7 project folder.",
            code=2,
        )
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    console.print(
        f"[success]{glyph}[/success] Wrote {escape(str(out))}: six cases, seed {seed}"
        f"{', --vision' if vision else ''}.",
        soft_wrap=True,
    )
    console.print(
        "[muted]Next:[/muted] for each case, fill in diagnosis, evidence and fix; then run "
        "uv run benchtop grade . in the project folder",
        soft_wrap=True,
    )


def _chosen(assigned: tuple[AssignedCase, ...], cases: list[str] | None) -> tuple[AssignedCase, ...]:
    if not cases:
        return assigned
    labels = {case.label for case in assigned}
    wanted = [label.strip().lower() for value in cases for label in value.split(",") if label.strip()]
    unknown = [label for label in wanted if label not in labels]
    if unknown:
        fail(
            f"There is no {unknown[0]}.",
            cause=f"every seed has {CASES_PER_LEARNER} cases, case-1 to case-{CASES_PER_LEARNER}.",
            fix="use --case case-1 … --case case-6, or leave --case out to generate all six.",
            code=2,
        )
    return tuple(case for case in assigned if case.label in wanted)


def _one(case: AssignedCase, out: Path, *, episodes: int, clean: bool, console: Console) -> WrittenCase:
    from benchtop_lab.clinic.build import build_case  # noqa: PLC0415
    from benchtop_lab.clinic.write import write_case  # noqa: PLC0415

    what = f"{case.label}{' (clean)' if clean else ''}: recording {episodes} demonstrations"
    with _status(console, what) as status:

        def progress(saved: int) -> None:
            if isinstance(status, Status):
                status.update(
                    escape(f"{case.label}: filmed {saved}/{episodes} episodes") + "\N{HORIZONTAL ELLIPSIS}"
                )

        built = build_case(case, episodes, clean=clean)
        return write_case(built, out, episodes=episodes, on_episode=progress)


def _status(console: Console, message: str) -> AbstractContextManager[object]:
    """A spinner on an interactive terminal; nothing otherwise (CI logs stay clean)."""
    if console.is_terminal:
        return console.status(escape(message) + "\N{HORIZONTAL ELLIPSIS}")
    return nullcontext()


def _print_written(written: list[WrittenCase], console: Console, *, clean: bool) -> None:
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    table = Table(header_style="accent", pad_edge=False, box=None)
    table.add_column("", no_wrap=True)
    table.add_column("Case", no_wrap=True)
    table.add_column("Episodes", justify="right", no_wrap=True)
    table.add_column("Cameras", no_wrap=True)
    table.add_column("Folder", overflow="fold")
    for case in written:
        cameras = ", ".join(case.case_file.deployment.cameras) or "none"
        table.add_row(
            f"[success]{glyph}[/success]",
            case.case_file.label,
            str(case.case_file.episodes),
            cameras,
            escape(str(case.folder)),
        )
    console.print(table)
    if not written:
        return
    first = written[0].folder
    if clean:
        console.print(
            "[muted]Clean variants: train on each exactly as on its case to measure the baseline.[/muted]",
            soft_wrap=True,
        )
    else:
        console.print(f"[muted]Next:[/muted] read {escape(str(first / 'BRIEF.md'))}", soft_wrap=True)


# `deploy` lives in its own module (it imports the grader); importing it registers it on `clinic_app`.
from benchtop_lab.clinic import deploy_cli as _deploy_cli  # noqa: E402

del _deploy_cli
