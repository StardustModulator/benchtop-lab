# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P5's starter files leave exactly the learner's work undone, and the reference solution does it.

These check the repository as shipped: once you fill in `starter/` (chapter 4), the tests that expect an
unfinished starter fail, which is expected. To check your own work, run
`P5_CHECK=starter uv run pytest tests/test_p5_denoise.py -q` instead.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ReflectionCriterion
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections

PROJECT: Final = Path(__file__).resolve().parents[1]
STARTER: Final = PROJECT / "starter"
SOLUTION: Final = PROJECT / "solution"
SCRIPT: Final = "denoise_by_hand.py"
TODOS: Final = ("regression_answer", "add_noise", "ideal_denoiser", "ddim_step")


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _run(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(folder / SCRIPT), *args],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=300,  # generous: the shared build host can be heavily loaded
        check=False,
    )


def test_both_folders_hold_the_same_files() -> None:
    names = {SCRIPT, "reflections.md"}
    assert {p.name for p in STARTER.iterdir() if p.name != "__pycache__"} == names
    assert {p.name for p in SOLUTION.iterdir() if p.name != "__pycache__"} == names


def test_the_starter_has_four_numbered_todos_each_raising_its_hint() -> None:
    text = (STARTER / SCRIPT).read_text(encoding="utf-8")
    functions = _functions(STARTER / SCRIPT)
    for number, name in enumerate(TODOS, start=1):
        assert f"# TODO {number} " in text
        body = functions[name].body
        raised = body[-1]
        assert isinstance(raised, ast.Raise), f"{name} should only raise its TODO"
        message = ast.unparse(raised)
        assert f"TODO {number} ({name})" in message
        assert len([n for n in body if not isinstance(n, ast.Expr)]) == 1, f"{name}: the answer is left out"
    assert text.count("raise NotImplementedError") == len(TODOS)


def test_the_starter_and_solution_differ_only_in_the_todo_bodies() -> None:
    starter, solution = _functions(STARTER / SCRIPT), _functions(SOLUTION / SCRIPT)
    assert set(starter) == set(solution)
    for name in set(starter) - set(TODOS):
        assert ast.dump(starter[name]) == ast.dump(solution[name]), f"{name} differs"
    for name in TODOS:  # same signature and docstring
        assert ast.dump(starter[name].args) == ast.dump(solution[name].args)
        assert ast.get_docstring(starter[name]) == ast.get_docstring(solution[name])


def test_the_unfinished_starter_stops_at_todo_1_with_its_hint() -> None:
    done = _run(STARTER)
    assert done.returncode == 1
    assert done.stdout == ""
    assert done.stderr.startswith("Not finished yet. TODO 1 (regression_answer): ")
    assert "Traceback" not in done.stderr


def test_the_solution_prints_chapter_4s_recorded_output() -> None:
    done = _run(SOLUTION)
    assert done.returncode == 0, done.stderr
    assert done.stdout == (PROJECT / "reference" / "denoise-by-hand.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args",
    [["--steps", "0"], ["--steps", "101"], ["--samples", "0"], ["--demos", "0"], ["--demos", "10001"]],
)
def test_the_script_refuses_impossible_settings(args: list[str]) -> None:
    done = _run(SOLUTION, *args)
    assert done.returncode == 2
    assert "--steps must be 1 to 100" in done.stderr


@pytest.mark.parametrize(("folder", "answered"), [(STARTER, False), (SOLUTION, True)])
def test_reflections_have_every_heading_and_only_the_solution_answers(folder: Path, answered: bool) -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    grades = rubric.grades
    levels = [*grades.pass_, *grades.merit, *grades.distinction]
    criteria = [c for c in levels if isinstance(c, ReflectionCriterion)]
    text = (folder / "reflections.md").read_text(encoding="utf-8")
    answers = parse_reflections(text)
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == [
        r.id for r in rubric.reflections
    ]
    for criterion in criteria:
        words = count_words(answers.get(criterion.reflection, ""))
        if answered:
            assert words >= criterion.min_words, f"{criterion.reflection}: {words} words"
        else:
            assert words == 0, f"the starter answers {criterion.reflection}"
