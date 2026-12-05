# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P0 tour quiz (quiz.yaml) and its key (quiz-key.yaml) agree with each other, the lesson and rubric."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import CheckCriterion

PROJECT = Path(__file__).resolve().parents[1]
LESSON = PROJECT / "lesson"
CHOICES = ("a", "b", "c", "d")


def _load(name: str) -> dict[str, Any]:
    data = yaml.safe_load((PROJECT / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{name} must be a mapping"
    return data


@pytest.fixture(scope="module")
def quiz() -> dict[str, Any]:
    return _load("quiz.yaml")


@pytest.fixture(scope="module")
def key() -> dict[str, Any]:
    return _load("quiz-key.yaml")


def _score(answers: dict[str, str], key: dict[str, Any]) -> float:
    """Percent of questions answered right, the way the rubric's `quiz_score` check is defined."""
    right = sum(1 for qid, entry in key["answers"].items() if answers.get(qid) == entry["answer"])
    return 100 * right / len(key["answers"])


def test_ten_questions_with_ids_q01_to_q10(quiz: dict[str, Any]) -> None:
    assert quiz["project"] == "p0_setup"
    assert [q["id"] for q in quiz["questions"]] == [f"q{i:02d}" for i in range(1, 11)]


def test_every_question_has_four_distinct_non_empty_choices(quiz: dict[str, Any]) -> None:
    for question in quiz["questions"]:
        choices = question["choices"]
        assert tuple(choices) == CHOICES, question["id"]
        texts = [str(text).strip() for text in choices.values()]
        assert all(texts), question["id"]
        assert len(set(texts)) == len(texts), f"{question['id']} repeats a choice"


def test_every_question_points_at_an_existing_chapter(quiz: dict[str, Any]) -> None:
    for question in quiz["questions"]:
        assert re.fullmatch(r"0[1-7]-[a-z0-9-]+", question["chapter"]), question["id"]
        assert (LESSON / f"{question['chapter']}.md").is_file(), question["chapter"]


def test_the_quiz_covers_every_chapter_with_content(quiz: dict[str, Any]) -> None:
    covered = {question["chapter"][:2] for question in quiz["questions"]}
    assert covered == {"02", "03", "04", "05", "06"}


def test_the_key_answers_exactly_the_quiz_with_a_valid_letter_and_a_reason(
    quiz: dict[str, Any], key: dict[str, Any]
) -> None:
    assert key["project"] == quiz["project"]
    assert list(key["answers"]) == [q["id"] for q in quiz["questions"]]
    for qid, entry in key["answers"].items():
        assert entry["answer"] in CHOICES, qid
        assert len(str(entry["why"]).split()) >= 10, f"{qid} needs an explanation, not just a letter"


def test_the_right_answers_are_not_all_in_one_position(key: dict[str, Any]) -> None:
    letters = [entry["answer"] for entry in key["answers"].values()]
    assert {letters.count(letter) for letter in CHOICES} <= {2, 3}, "spread the right answers over a-d"


def test_the_pass_mark_matches_the_rubric(quiz: dict[str, Any]) -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    thresholds = {
        (level, criterion.check): criterion.value
        for level, criterion in rubric.grades.by_level()
        if isinstance(criterion, CheckCriterion) and criterion.check == "quiz_score"
    }
    assert thresholds == {("pass", "quiz_score"): quiz["pass_percent"], ("distinction", "quiz_score"): 100}


def test_the_key_scores_100_and_one_wrong_answer_scores_90(key: dict[str, Any]) -> None:
    answers = {qid: entry["answer"] for qid, entry in key["answers"].items()}
    assert _score(answers, key) == 100
    wrong = "a" if answers["q01"] != "a" else "b"
    assert _score({**answers, "q01": wrong}, key) == 90


def test_the_placeholder_answers_shown_in_the_lesson_fail(quiz: dict[str, Any], key: dict[str, Any]) -> None:
    page = (LESSON / "07-quiz-and-hand-in.md").read_text(encoding="utf-8")
    block = re.search(r"```json\n(?P<body>\{.*?\})\n```", page, re.S)
    assert block is not None, "the hand-in chapter shows the answers file format"
    placeholder = json.loads(block["body"])
    assert list(placeholder) == [q["id"] for q in quiz["questions"]]
    assert _score(placeholder, key) < quiz["pass_percent"], "the example must not be a passing answer sheet"


def test_the_hand_in_chapter_renders_this_quiz() -> None:
    page = (LESSON / "07-quiz-and-hand-in.md").read_text(encoding="utf-8")
    assert "<!-- benchtop:quiz projects/p0_setup/quiz.yaml -->" in page


def test_the_right_answer_is_rarely_the_longest_choice(quiz: dict[str, Any], key: dict[str, Any]) -> None:
    longest = [
        max(q["choices"], key=lambda letter: len(str(q["choices"][letter]))) for q in quiz["questions"]
    ]
    right = [entry["answer"] for entry in key["answers"].values()]
    assert sum(a == b for a, b in zip(longest, right, strict=True)) <= 3, (
        "the longest choice gives the answer away"
    )
