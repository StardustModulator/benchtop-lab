# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real mat`: every paper by default, one on request; unknown papers and folders refused."""

from __future__ import annotations

from typing import TYPE_CHECKING

from typer.testing import CliRunner

from benchtop_lab.cli import app

if TYPE_CHECKING:
    from pathlib import Path


def _run(args: list[str]) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["real", "mat", *args], env={"NO_COLOR": "1", "COLUMNS": "100"})
    return result.exit_code, result.output


def test_default_writes_every_paper(tmp_path: Path) -> None:
    code, output = _run(["--out", str(tmp_path)])
    assert code == 0, output
    names = sorted(p.name for p in tmp_path.iterdir())
    assert len([n for n in names if n.endswith(".pdf")]) == 4
    assert len([n for n in names if n.endswith(".svg")]) == 6
    assert "mat.json" in names
    for label in ("A3", "US Tabloid", "A4 (2 sheets)", "US Letter (2 sheets)"):
        assert label in output
    assert "print the PDF at 100 %" in output
    assert "\x1b[" not in output  # NO_COLOR


def test_one_paper_case_insensitive(tmp_path: Path) -> None:
    code, output = _run(["--paper", "Letter", "--out", str(tmp_path)])
    assert code == 0, output
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "benchtop-grid-3x3-v1-letter-sheet1.svg",
        "benchtop-grid-3x3-v1-letter-sheet2.svg",
        "benchtop-grid-3x3-v1-letter.pdf",
        "mat.json",
    ]


def test_unknown_paper_is_refused_with_the_choices(tmp_path: Path) -> None:
    code, output = _run(["--paper", "b5", "--out", str(tmp_path)])
    assert code == 2
    assert "Unknown paper 'b5'" in output
    assert "a3, tabloid, a4, letter" in output
    assert "Next:" in output
    assert not list(tmp_path.iterdir())


def test_unwritable_folder_is_refused(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    code, output = _run(["--paper", "a3", "--out", str(blocker / "mat")])
    assert code == 2
    assert "Cannot write the mat" in output
    assert "--out" in output
