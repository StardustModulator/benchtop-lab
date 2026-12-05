# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Quizzes: loading quiz.yaml and its key, reading answers, and scoring them (benchtop_grade.quiz)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchtop_core.errors import BenchtopError
from benchtop_grade.quiz import (
    MAX_ANSWERS_BYTES,
    Quiz,
    QuizKey,
    load_quiz,
    load_quiz_key,
    read_answers,
    score_answers,
)

P0 = Path(__file__).resolve().parents[3] / "projects" / "p0_setup"


def _quiz(**overrides: Any) -> Quiz:
    data: dict[str, Any] = {
        "project": "p0_test",
        "pass_percent": 80,
        "questions": [
            {"id": "q1", "chapter": "01-a", "text": "One?", "choices": {"a": "yes", "b": "no"}},
            {"id": "q2", "chapter": "01-a", "text": "Two?", "choices": {"a": "x", "b": "y", "c": "z"}},
        ],
    }
    return Quiz.model_validate(data | overrides)


def _key(**answers: str) -> QuizKey:
    chosen = answers or {"q1": "a", "q2": "c"}
    return QuizKey.model_validate(
        {
            "project": "p0_test",
            "answers": {qid: {"answer": a, "why": "Because."} for qid, a in chosen.items()},
        }
    )


def test_the_p0_quiz_and_key_load_and_the_key_scores_100() -> None:
    quiz, key = load_quiz(P0 / "quiz.yaml"), load_quiz_key(P0 / "quiz-key.yaml")
    answers = {qid: entry.answer for qid, entry in key.answers.items()}
    score = score_answers(quiz, key, answers)
    assert (score.right, score.total, score.percent) == (10, 10, 100.0)
    assert quiz.question("q01") is not None
    assert quiz.question("q99") is None


def test_scoring_ignores_case_and_spaces_and_says_what_did_not_count() -> None:
    answers: dict[str, object] = {"q1": " A ", "q2": "b", "extra": "a"}
    score = score_answers(_quiz(), _key(), answers)
    assert (score.right, score.percent) == (1, 50.0)
    assert score.wrong == ("q2",)
    assert score.unknown == ("extra",)


@pytest.mark.parametrize(
    ("value", "field"),
    [
        (None, "unanswered"),
        ("", "unanswered"),
        ("  ", "unanswered"),
        ("d", "invalid"),
        (3, "invalid"),
        (["a"], "invalid"),
        ("ab", "invalid"),
    ],
)
def test_missing_or_impossible_answers_never_count(value: object, field: str) -> None:
    score = score_answers(_quiz(), _key(), {"q1": "a", "q2": value})
    assert score.right == 1
    assert getattr(score, field) == ("q2",)
    absent = score_answers(_quiz(), _key(), {"q1": "a"})
    assert absent.unanswered == ("q2",)


def test_an_answer_to_every_choice_cannot_game_the_score() -> None:
    score = score_answers(_quiz(), _key(), {"q1": "a,b", "q2": "abc"})
    assert score.right == 0
    assert score.invalid == ("q1", "q2")


@pytest.mark.parametrize(
    ("key", "message"),
    [
        (_key(q1="a"), "no answer for q2"),
        (_key(q1="a", q2="c", q3="a"), "questions the quiz does not ask: q3"),
        (_key(q1="a", q2="d"), "q2's answer 'd' is not one of its choices"),
    ],
)
def test_a_key_that_does_not_match_the_quiz_is_refused(key: QuizKey, message: str) -> None:
    with pytest.raises(BenchtopError, match=message):
        score_answers(_quiz(), key, {})


def test_a_key_for_another_project_is_refused() -> None:
    with pytest.raises(BenchtopError, match="the key is for p0_test, the quiz for p1_other"):
        score_answers(_quiz(project="p1_other"), _key(), {})


def test_question_ids_must_be_unique() -> None:
    same = {"id": "q1", "chapter": "c", "text": "t", "choices": {"a": "1", "b": "2"}}
    with pytest.raises(ValueError, match="question ids repeat: q1"):
        _quiz(questions=[same, same])


def test_read_answers_returns_the_object(tmp_path: Path) -> None:
    path = tmp_path / "quiz.json"
    path.write_text(json.dumps({"q1": "a", "q2": None}))
    assert read_answers(path) == {"q1": "a", "q2": None}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "There are no quiz answers at"),
        ('{"q1": "a",}', "is not a readable JSON file"),
        ('["a", "b"]', "holds a JSON list, not an object"),
        ("x" * (MAX_ANSWERS_BYTES + 1), "too large for quiz answers"),
        ('{"q1": "a", "q2": "b", "q1": "c"}', "q1 answered more than once"),
        ("[" * 20_000 + "]" * 20_000, "is not a readable JSON file"),
        (b'{"q1": "\xff"}', "is not a readable JSON file"),
    ],
    ids=["missing", "syntax", "list", "large", "duplicate", "nested", "not-utf8"],
)
def test_read_answers_explains_a_file_it_cannot_use(
    tmp_path: Path, text: str | bytes | None, message: str
) -> None:
    path = tmp_path / "quiz.json"
    if isinstance(text, bytes):
        path.write_bytes(text)
    elif text is not None:
        path.write_text(text)
    with pytest.raises(BenchtopError, match=message) as raised:
        read_answers(path)
    assert '{"q01": "b"' in raised.value.fix


def test_loading_a_broken_quiz_file_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "quiz.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "project": "p0_test", "questions": []}))
    with pytest.raises(BenchtopError, match=r"quiz\.yaml"):
        load_quiz(path)
    with pytest.raises(BenchtopError, match="does not exist"):
        load_quiz_key(tmp_path / "quiz-key.yaml")
