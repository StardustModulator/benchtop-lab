# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real mat`: write the printable grid mat (PDF, SVG and `mat.json`) for one paper or all of them.

The files come from `benchtop_real.mat`; this module only parses options, writes and reports. Exit status 0
when every file was written, 2 when the folder cannot be written.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer
from rich.markup import escape
from rich.table import Table

from benchtop_lab.completion import complete_paper
from benchtop_lab.console import make_console
from benchtop_lab.errors import fail
from benchtop_real.mat import PAPERS, paper, write_mat
from benchtop_real.mat.geometry import MAT_ID, RULER_MM

if TYPE_CHECKING:
    from benchtop_real.mat import MatFiles, Paper

__all__ = ["DEFAULT_OUT", "mat"]

DEFAULT_OUT: Final = Path("outputs/benchtop/real/mat")
_PAPER_KEYS: Final = ", ".join(item.key for item in PAPERS)


def _papers(value: str) -> tuple[Paper, ...]:
    if value.strip().lower() == "all":
        return PAPERS
    try:
        return (paper(value),)
    except ValueError as error:
        fail(
            str(error),
            cause="A3 and US Tabloid print the mat on one sheet; A4 and US Letter on two sheets taped "
            "together.",
            fix=f"benchtop real mat --paper a3 (or one of {_PAPER_KEYS}, or all)",
            code=2,
        )


def mat(
    paper_name: Annotated[
        str,
        typer.Option(
            "--paper",
            autocompletion=complete_paper,
            help=f"Paper to print on: {_PAPER_KEYS}, or all. A3 and tabloid take one sheet; a4 and letter "
            "take two, taped together.",
        ),
    ] = "all",
    out: Annotated[
        Path, typer.Option(help="Folder for the PDF, SVG and mat.json files.", file_okay=False)
    ] = DEFAULT_OUT,
) -> None:
    """Write the printable grid mat for real evaluations: 3 × 3 zones A1–C3, fiducials and a scale ruler."""
    targets = _papers(paper_name)
    written: list[tuple[Paper, MatFiles]] = []
    for target in targets:
        try:
            written.append((target, write_mat(out, target)))
        except OSError as error:
            fail(
                f"Cannot write the mat to {out}.",
                cause=str(error.strerror or error),
                fix="Pass a folder you can write to with --out.",
                code=2,
            )
    console = make_console()
    console.print(f"[bold]Grid mat[/bold] {MAT_ID} [muted]→ {escape(str(out))}[/muted]")
    table = Table(box=None, pad_edge=False, show_edge=False, header_style="muted")
    table.add_column("Paper")
    table.add_column("Sheets", justify="right")
    table.add_column("Print this PDF", overflow="fold")
    for target, files in written:
        table.add_row(target.label, str(target.tiles), escape(files.pdf.name))
    console.print(table)
    console.print("[muted]Also: one SVG per sheet (same name, .svg; -sheet1/-sheet2 for two sheets).[/muted]")
    console.print(f"Geometry: {escape(written[0][1].spec.name)} (base-frame millimetres)")
    console.print(
        f"[accent]Next:[/accent] print the PDF at 100 % (actual size, no fit-to-page), check that the ruler "
        f"measures {RULER_MM:g} mm, then lay it out as the docs guide 'Print the grid mat' says "
        "(docs/guides/grid-mat.md)."
    )
