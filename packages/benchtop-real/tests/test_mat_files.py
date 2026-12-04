# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Writing the mat's files, and the copies in `hardware/grid-mat/` staying equal to the generator."""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import pytest

from benchtop_real.mat import PAPERS, Paper, mat_spec, paper, write_mat
from benchtop_real.mat.files import SPEC_FILE, mat_file_stem, mat_files

ROOT = Path(__file__).resolve().parents[3]
HARDWARE = ROOT / "hardware" / "grid-mat"
DOCS = ROOT / "docs" / "assets" / "grid-mat"
COPIES = {"hardware": (HARDWARE, "hardware/grid-mat"), "docs": (DOCS, "docs/assets/grid-mat")}


_STREAM = re.compile(rb"<< /Length \d+ /Filter /FlateDecode >>\nstream\n(.*?)\nendstream", re.DOTALL)
_XREF = re.compile(rb"\nxref\n.*", re.DOTALL)


def _normalised(data: bytes, name: str) -> bytes:
    """A PDF with its streams inflated and no offsets, so another zlib build's bytes still compare equal."""
    if not name.endswith(".pdf"):
        return data
    inflated = _STREAM.sub(lambda m: b"stream\n" + zlib.decompress(m[1]) + b"\nendstream", data)
    return _XREF.sub(b"", inflated)


def test_normalising_ignores_compression_but_not_content() -> None:
    pdf = mat_files(paper("a3"))["benchtop-grid-3x3-v1-a3.pdf"]
    recompressed = _STREAM.sub(
        lambda m: (
            b"<< /Length 0 /Filter /FlateDecode >>\nstream\n"
            + zlib.compress(zlib.decompress(m[1]), 1)
            + b"\nendstream"
        ),
        pdf,
    )
    assert recompressed != pdf
    assert _normalised(recompressed, "x.pdf") == _normalised(pdf, "x.pdf")
    other = mat_files(paper("tabloid"))["benchtop-grid-3x3-v1-tabloid.pdf"]
    assert _normalised(other, "x.pdf") != _normalised(pdf, "x.pdf")


def test_write_mat_writes_the_pdf_one_svg_per_sheet_and_the_spec(tmp_path: Path) -> None:
    files = write_mat(tmp_path / "new" / "mat", paper("a4"))
    assert files.pdf.name == "benchtop-grid-3x3-v1-a4.pdf"
    assert [p.name for p in files.svgs] == [
        "benchtop-grid-3x3-v1-a4-sheet1.svg",
        "benchtop-grid-3x3-v1-a4-sheet2.svg",
    ]
    assert json.loads(files.spec.read_text(encoding="utf-8")) == mat_spec()
    single = write_mat(tmp_path / "new" / "mat", paper("a3"))
    assert [p.name for p in single.svgs] == ["benchtop-grid-3x3-v1-a3.svg"]
    assert not list((tmp_path / "new" / "mat").glob(".*.tmp"))


def test_rewriting_gives_the_same_bytes(tmp_path: Path) -> None:
    first = write_mat(tmp_path, paper("letter")).pdf.read_bytes()
    assert write_mat(tmp_path, paper("letter")).pdf.read_bytes() == first


@pytest.mark.parametrize("copy", COPIES)
@pytest.mark.parametrize("target", PAPERS, ids=lambda p: p.key)
def test_committed_mat_files_match_the_generator(target: Paper, copy: str) -> None:
    """Regenerate with: uv run benchtop real mat --out hardware/grid-mat (and --out docs/assets/grid-mat)."""
    folder, name_in_repo = COPIES[copy]
    fix = f"run: uv run benchtop real mat --out {name_in_repo}"
    for name, data in mat_files(target).items():
        committed = folder / name
        assert committed.is_file(), f"{committed} is missing; {fix}"
        assert _normalised(committed.read_bytes(), name) == _normalised(data, name), f"{name} is stale; {fix}"


def test_mat_folders_hold_only_generated_files_and_the_readme() -> None:
    expected = {SPEC_FILE}
    for target in PAPERS:
        expected |= set(mat_files(target))
        assert mat_file_stem(target).startswith("benchtop-grid-3x3-v1-")
    assert {p.name for p in HARDWARE.iterdir()} == expected | {"README.md"}
    assert {p.name for p in DOCS.iterdir()} == expected
