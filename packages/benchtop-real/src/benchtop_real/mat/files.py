# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write the mat's files: one PDF per paper, one SVG per sheet, and `mat.json` with the geometry.

Names are `<mat id>-<paper>.pdf` and `<mat id>-<paper>.svg` (or `…-<paper>-sheet1.svg` and `-sheet2.svg` for a
two-sheet print). The output is deterministic, so regenerating a file rewrites the same bytes; the copies in
the repository's `hardware/grid-mat/` folder are checked against the generator by a test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_real.mat.geometry import MAT_ID, mat_spec
from benchtop_real.mat.layout import sheets
from benchtop_real.mat.pdf import render_pdf
from benchtop_real.mat.svg import render_svg

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_real.mat.layout import Paper

__all__ = ["SPEC_FILE", "MatFiles", "mat_file_stem", "mat_files", "spec_json", "write_mat"]

SPEC_FILE: Final = "mat.json"
"""The geometry file written beside the printable files."""


@dataclass(frozen=True)
class MatFiles:
    """The files written for one paper.

    Attributes:
        pdf: The printable PDF (every sheet).
        svgs: One SVG per sheet.
        spec: `mat.json`.
    """

    pdf: Path
    svgs: tuple[Path, ...]
    spec: Path


def mat_file_stem(target: Paper) -> str:
    """File name stem for a paper, e.g. `benchtop-grid-3x3-v1-a3`."""
    return f"{MAT_ID}-{target.key}"


def spec_json() -> str:
    """`mat.json`'s text: the geometry, indented, with a trailing newline."""
    return json.dumps(mat_spec(), indent=2, ensure_ascii=False) + "\n"


def mat_files(target: Paper) -> dict[str, bytes]:
    """Every file for one paper, by file name, without writing anything.

    Args:
        target: The paper.

    Returns:
        The PDF, the SVG(s) and `mat.json`, as bytes.
    """
    pages = sheets(target)
    stem = mat_file_stem(target)
    files = {f"{stem}.pdf": render_pdf(pages, title=pages[0].title)}
    for page in pages:
        suffix = f"-sheet{page.number}" if page.count > 1 else ""
        files[f"{stem}{suffix}.svg"] = render_svg(page).encode()
    files[SPEC_FILE] = spec_json().encode()
    return files


def write_mat(out: Path, target: Paper) -> MatFiles:
    """Write the mat for `target` into the folder `out` (created if missing).

    Args:
        out: Destination folder.
        target: The paper.

    Returns:
        The paths written. Existing files of the same names are replaced (the content is deterministic).
    """
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, data in mat_files(target).items():
        path = out / name
        tmp = path.with_name(f".{name}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        written[name] = path
    stem = mat_file_stem(target)
    return MatFiles(
        pdf=written[f"{stem}.pdf"],
        svgs=tuple(path for name, path in written.items() if name.endswith(".svg")),
        spec=written[SPEC_FILE],
    )
