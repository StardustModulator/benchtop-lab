# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every program the P1 lesson shows still prints exactly the output the lesson shows beside it.

The lesson includes `lesson/code/<name>.py` and its recorded output `lesson/code/<name>.txt` with snippets
(`--8<--`), so the page, the program and its output cannot drift apart silently.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
CODE = PROJECT / "lesson" / "code"
PROGRAMS = sorted(CODE.glob("*.py"))


def test_every_program_has_its_recorded_output_and_the_reverse() -> None:
    assert PROGRAMS, "no lesson programs found"
    assert {p.stem for p in PROGRAMS} == {p.stem for p in CODE.glob("*.txt")}


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: p.stem)
def test_the_program_prints_its_recorded_output(program: Path) -> None:
    run = subprocess.run(
        [sys.executable, str(program)], cwd=ROOT, capture_output=True, text=True, timeout=120, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    expected = program.with_suffix(".txt").read_text(encoding="utf-8")
    assert run.stdout == expected, (
        f"regenerate: uv run python {program.relative_to(ROOT)} > {program.stem}.txt"
    )


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: p.stem)
def test_the_lesson_shows_the_program_and_its_output(program: Path) -> None:
    pages = "\n".join(page.read_text(encoding="utf-8") for page in (PROJECT / "lesson").glob("*.md"))
    relative = program.relative_to(ROOT).as_posix()
    assert f'--8<-- "{relative}"' in pages
    assert f'--8<-- "{relative.removesuffix(".py")}.txt"' in pages
