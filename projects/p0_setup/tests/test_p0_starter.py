# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0's starter files leave exactly the learner's work undone, and the reference solution does it."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ReflectionCriterion
from benchtop_grade.quiz import load_quiz, load_quiz_key, score_answers
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections

PROJECT = Path(__file__).resolve().parents[1]
STARTER = PROJECT / "starter"
SOLUTION = PROJECT / "solution"
CHAPTER_5 = PROJECT / "lesson" / "05-look-inside-the-dataset.md"


def _code_lines(path: Path) -> list[str]:
    """The script's code lines: no comments, blank lines, licence header or module docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstring = ast.get_docstring(tree)
    lines = path.read_text(encoding="utf-8").splitlines()
    first = tree.body[1].lineno if docstring else tree.body[0].lineno
    return [line for line in lines[first - 1 :] if line.strip() and not line.lstrip().startswith("#")]


def test_both_folders_hold_the_same_files() -> None:
    names = {"tour_dataset.py", "quiz.json", "reflections.md"}
    assert {p.name for p in STARTER.iterdir()} == names
    assert {p.name for p in SOLUTION.iterdir()} == names


def test_the_starter_script_has_three_numbered_todos_and_nothing_the_solution_lacks() -> None:
    text = (STARTER / "tour_dataset.py").read_text(encoding="utf-8")
    assert re.findall(r"# TODO (\d):", text) == ["1", "2", "3"]
    solution = set(_code_lines(SOLUTION / "tour_dataset.py"))
    assert set(_code_lines(STARTER / "tour_dataset.py")) <= solution
    assert "for name, feature in meta.features.items():" not in text  # the TODOs stay undone


def test_the_solution_script_is_the_one_chapter_5_shows() -> None:
    page = CHAPTER_5.read_text(encoding="utf-8")
    blocks = [block for block in re.findall(r"```python\n(.*?)```", page, re.S) if "LeRobotDataset(" in block]
    assert len(blocks) == 1
    shown = [line.strip() for line in blocks[0].splitlines() if line.strip()]
    assert shown == [line.strip() for line in _code_lines(SOLUTION / "tour_dataset.py")]
    assert "starter/tour_dataset.py" in page


def test_the_starter_quiz_is_blank_and_the_solution_quiz_scores_100() -> None:
    quiz, key = load_quiz(PROJECT / "quiz.yaml"), load_quiz_key(PROJECT / "quiz-key.yaml")
    blank = json.loads((STARTER / "quiz.json").read_text())
    assert list(blank) == [question.id for question in quiz.questions]
    assert set(blank.values()) == {""}
    starter_score = score_answers(quiz, key, blank)
    assert starter_score.right == 0
    assert len(starter_score.unanswered) == len(quiz.questions)
    assert score_answers(quiz, key, json.loads((SOLUTION / "quiz.json").read_text())).percent == 100.0


@pytest.mark.parametrize(
    ("folder", "answered"), [(STARTER, False), (SOLUTION, True)], ids=["starter", "solution"]
)
def test_reflections_have_every_heading_and_only_the_solution_answers(folder: Path, answered: bool) -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    answers = parse_reflections((folder / "reflections.md").read_text(encoding="utf-8"))
    assert list(answers) == [reflection.id for reflection in rubric.reflections]
    minimum = {
        criterion.reflection: criterion.min_words
        for _, criterion in rubric.grades.by_level()
        if isinstance(criterion, ReflectionCriterion)
    }
    for reflection, words in minimum.items():
        if answered:
            assert count_words(answers[reflection]) >= words, reflection
        else:
            assert answers[reflection] == "", "the starter's prompts are comments, not answers"
