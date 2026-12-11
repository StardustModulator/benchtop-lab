# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6's starter files leave exactly the learner's work undone, and the reference solution does it.

These check the repository as shipped: once you fill in `starter/` (chapter 4), the tests that expect an
unfinished starter fail, which is expected. To check your own work, run
`P6_CHECK=starter uv run pytest tests/test_p6_lora.py -q` instead.
"""

from __future__ import annotations

import ast
import re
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
SCRIPT: Final = "lora_by_hand.py"
TODOS: Final = ("lora_parameters", "init_adapter", "merge", "adapted")
COMMENT: Final = re.compile(r"<!--.*?-->", re.S)


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _minimums() -> dict[str, int]:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    criteria = [
        c
        for level in (rubric.grades.pass_, rubric.grades.merit, rubric.grades.distinction)
        for c in level
        if isinstance(c, ReflectionCriterion)
    ]
    return {c.reflection: c.min_words for c in criteria}


def test_both_folders_hold_the_same_files() -> None:
    names = {"lora_by_hand.py", "reflections.md"}
    assert {p.name for p in STARTER.iterdir() if p.is_file()} == names
    assert {p.name for p in SOLUTION.iterdir() if p.is_file()} == names


def test_the_starter_leaves_exactly_the_four_todos() -> None:
    starter, solution = _functions(STARTER / SCRIPT), _functions(SOLUTION / SCRIPT)
    assert starter.keys() == solution.keys()
    for name, node in starter.items():
        if name in TODOS:
            body = node.body[1:] if isinstance(node.body[0], ast.Expr) else node.body  # skip the docstring
            assert len(body) == 1, name
            assert isinstance(body[0], ast.Raise), name
            assert f"TODO {TODOS.index(name) + 1} ({name})" in ast.unparse(body[0]), name
        else:
            assert ast.dump(node) == ast.dump(solution[name]), f"{name} must be the same in both"


def test_starter_and_solution_differ_only_inside_the_todos() -> None:
    def outside(path: Path) -> str:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in TODOS)]
        return ast.dump(tree)

    assert outside(STARTER / SCRIPT) == outside(SOLUTION / SCRIPT)
    signatures = {name: ast.dump(node.args) for name, node in _functions(SOLUTION / SCRIPT).items()}
    for name, node in _functions(STARTER / SCRIPT).items():
        assert ast.dump(node.args) == signatures[name], name
        assert ast.get_docstring(node) == ast.get_docstring(_functions(SOLUTION / SCRIPT)[name]), name


def test_the_starter_stops_at_todo_1_with_its_hint() -> None:
    done = subprocess.run(
        [sys.executable, str(STARTER / SCRIPT)],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 1
    assert done.stderr.startswith("Stopped at a TODO. TODO 1 (lora_parameters):")
    assert "Traceback" not in done.stderr


def test_the_todos_run_in_their_numbered_order() -> None:
    """Each TODO is first called after the ones before it, so the starter stops at them in order."""
    source = (SOLUTION / SCRIPT).read_text(encoding="utf-8")
    report = source[source.index("def _report(") :]
    firsts = [report.index(f"{name}(") for name in TODOS]
    assert firsts == sorted(firsts)


def test_the_solution_runs() -> None:
    done = subprocess.run(
        [sys.executable, str(SOLUTION / SCRIPT), "--ranks", "4", "--steps", "50"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "random inputs: yes" in done.stdout


def test_the_reflections_template_has_every_heading_and_no_answer() -> None:
    text = (STARTER / "reflections.md").read_text(encoding="utf-8")
    answers = parse_reflections(text)
    assert set(answers) == set(_minimums())
    for heading, answer in answers.items():
        assert count_words(COMMENT.sub("", answer)) == 0, heading


@pytest.mark.parametrize("reflection", ["predictions", "architecture", "paraphrases"])
def test_the_model_answer_meets_every_word_count(reflection: str) -> None:
    answers = parse_reflections((SOLUTION / "reflections.md").read_text(encoding="utf-8"))
    minimum = _minimums()[reflection]
    assert count_words(answers[reflection]) >= minimum


def test_the_notebooks_reflections_cell_is_the_starter_template() -> None:
    """Section 10 of the P6 notebook holds the same three prompts as `starter/reflections.md`."""
    source = (PROJECT.parents[1] / "notebooks" / "src" / "p6_smolvla_after.py").read_text(encoding="utf-8")
    (cell,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == ["REFLECTIONS"]
    ]
    text = ast.literal_eval(cell.value)
    template = (STARTER / "reflections.md").read_text(encoding="utf-8")
    assert text == template[template.index("## predictions") :]
