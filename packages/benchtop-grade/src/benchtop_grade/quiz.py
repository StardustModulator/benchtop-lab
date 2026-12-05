# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Multiple-choice quizzes: a project's `quiz.yaml`, its `quiz-key.yaml`, and scoring a learner's answers.

A quiz is graded like any other measurement: the project's checker scores the learner's answers file and
puts the percentage into `checks.json` (P0's `quiz_score`), where the rubric's thresholds apply. The files:

```
quiz.yaml        schema_version, project, pass_percent, questions: [{id, chapter, text, choices: {a: ..}}]
quiz-key.yaml    schema_version, project, answers: {<question id>: {answer: <letter>, why: <explanation>}}
<answers>.json   {"<question id>": "<letter>", ...}, written by the learner
```

Scoring is deliberately plain: an answer counts when it is the key's letter, ignoring case and surrounding
spaces. A question left out or answered with something that is not one of its choices is wrong, and the
score says which; an answers file that names a question twice is refused, since it has no single answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import StrictModel, VersionedModel, raise_problems
from benchtop_grade.documents import load_yaml_document
from benchtop_grade.models import ProjectId  # noqa: TC001  (pydantic resolves it at runtime)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from benchtop_core.schema import Location

__all__ = [
    "MAX_ANSWERS_BYTES",
    "Question",
    "Quiz",
    "QuizAnswer",
    "QuizKey",
    "QuizScore",
    "load_quiz",
    "load_quiz_key",
    "read_answers",
    "score_answers",
]

MAX_ANSWERS_BYTES: Final = 64 * 1024
"""Largest answers file read; a quiz's answers are a few hundred bytes."""

QuestionId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
Letter = Annotated[str, StringConstraints(pattern=r"^[a-z]$")]
Prose = Annotated[str, StringConstraints(min_length=1, max_length=2000)]


class Question(StrictModel):
    """One multiple-choice question.

    Attributes:
        id: Stable id the answers file uses, e.g. `q01`.
        chapter: The lesson chapter it comes from (its file stem), for "go back and reread".
        text: The question.
        choices: Letter → choice text; two to six choices.
    """

    id: QuestionId
    chapter: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    text: Prose
    choices: Annotated[dict[Letter, Prose], Field(min_length=2, max_length=6)]


class Quiz(VersionedModel):
    """A project's `quiz.yaml`.

    Attributes:
        schema_version: Version of the quiz format.
        project: The project it belongs to.
        pass_percent: The share of right answers Pass needs, for the lesson's text; the rubric decides.
        questions: The questions, in order; ids are unique.
    """

    schema_version: Literal[1] = 1
    project: ProjectId
    pass_percent: Annotated[float, Field(ge=0, le=100)]
    questions: Annotated[list[Question], Field(min_length=1, max_length=100)]

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        ids = [question.id for question in self.questions]
        repeated = sorted({qid for qid in ids if ids.count(qid) > 1})
        problems: list[tuple[Location, str]] = (
            [(("questions",), f"question ids repeat: {', '.join(repeated)}")] if repeated else []
        )
        raise_problems(problems)
        return self

    def question(self, question_id: str) -> Question | None:
        """The question with this id, or `None`."""
        return next((question for question in self.questions if question.id == question_id), None)


class QuizAnswer(StrictModel):
    """The key's entry for one question.

    Attributes:
        answer: The right choice's letter.
        why: Why it is right (and the others are not), for the learner who reads the key afterwards.
    """

    answer: Letter
    why: Prose


class QuizKey(VersionedModel):
    """A project's `quiz-key.yaml`.

    Attributes:
        schema_version: Version of the key format.
        project: The project it belongs to.
        answers: Question id → its answer.
    """

    schema_version: Literal[1] = 1
    project: ProjectId
    answers: Annotated[dict[QuestionId, QuizAnswer], Field(min_length=1)]

    def check_against(self, quiz: Quiz) -> None:
        """Make sure the key answers exactly the quiz's questions, each with one of its choices.

        Raises:
            BenchtopError: If the key and the quiz disagree.
        """
        problems = []
        if self.project != quiz.project:
            problems.append(f"the key is for {self.project}, the quiz for {quiz.project}")
        asked = [question.id for question in quiz.questions]
        if missing := [qid for qid in asked if qid not in self.answers]:
            problems.append(f"no answer for {', '.join(missing)}")
        if extra := sorted(set(self.answers) - set(asked)):
            problems.append(f"answers for questions the quiz does not ask: {', '.join(extra)}")
        for question in quiz.questions:
            entry = self.answers.get(question.id)
            if entry is not None and entry.answer not in question.choices:
                problems.append(f"{question.id}'s answer {entry.answer!r} is not one of its choices")
        if problems:
            raise BenchtopError(
                f"The quiz key does not match the quiz of {quiz.project}: {'; '.join(problems)}.",
                cause="quiz.yaml was edited without updating quiz-key.yaml (or the other way round).",
                fix="Make every question in quiz.yaml have exactly one answer in quiz-key.yaml.",
            )


@dataclass(frozen=True)
class QuizScore:
    """How a learner's answers score against the key.

    Attributes:
        right: Questions answered with the key's letter.
        total: Questions in the quiz.
        wrong: Ids answered with another of the question's choices.
        unanswered: Ids with no answer (missing, empty, or `null`).
        invalid: Ids answered with something that is not one of the question's choices.
        unknown: Keys of the answers file that are not question ids (ignored).
    """

    right: int
    total: int
    wrong: tuple[str, ...] = ()
    unanswered: tuple[str, ...] = ()
    invalid: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()

    @property
    def percent(self) -> float:
        """Share of questions answered right, in percent (0 to 100)."""
        return 100.0 * self.right / self.total


def load_quiz(path: Path) -> Quiz:
    """Load and validate a `quiz.yaml`.

    Raises:
        BenchtopError: If the file is missing or does not validate.
    """
    return load_yaml_document(Quiz, path, what="Quiz", fix=f"Restore {path.name} from the repository.")


def load_quiz_key(path: Path) -> QuizKey:
    """Load and validate a `quiz-key.yaml`.

    Raises:
        BenchtopError: If the file is missing or does not validate.
    """
    fix = (
        f"Restore {path.name} from the repository (instructors grading blind: put your own copy of the key "
        "at that path before grading)."
    )
    return load_yaml_document(QuizKey, path, what="Quiz key", fix=fix)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    keys = [key for key, _ in pairs]
    if repeated := sorted({key for key in keys if keys.count(key) > 1}):
        msg = f"{', '.join(repeated)} answered more than once"
        raise ValueError(msg)
    return dict(pairs)


def read_answers(path: Path) -> dict[str, object]:
    """Read a learner's answers file: one JSON object of question id → letter.

    Values are returned as they are; `score_answers` decides what counts. A missing file is an error here;
    callers that treat it as "not answered yet" check for it first.

    Raises:
        BenchtopError: If the file is missing, too large, not UTF-8 JSON, or not a JSON object.
    """
    fix = f'Write {path.name} as one JSON object, one letter per question: {{"q01": "b", "q02": "a", ...}}.'
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_ANSWERS_BYTES + 1)
        if len(raw) > MAX_ANSWERS_BYTES:
            raise BenchtopError(
                f"{path} is more than {MAX_ANSWERS_BYTES:,} bytes, too large for quiz answers.",
                cause="The file is not an answers file (a dataset or log saved under the wrong name?).",
                fix=fix,
            )
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except FileNotFoundError as error:
        raise BenchtopError(
            f"There are no quiz answers at {path}.", cause="The quiz has not been answered yet.", fix=fix
        ) from error
    except (OSError, ValueError, RecursionError) as error:  # UnicodeDecodeError is a ValueError
        raise BenchtopError(
            f"{path} is not a readable JSON file: {error}.",
            cause="A missing comma or quote, a trailing comma, or the file was saved in another format.",
            fix=fix,
        ) from error
    if not isinstance(data, dict):
        raise BenchtopError(
            f"{path} holds a JSON {type(data).__name__}, not an object.",
            cause="Answers are keyed by id.",
            fix=fix,
        )
    return {str(key): value for key, value in data.items()}


def score_answers(quiz: Quiz, key: QuizKey, answers: Mapping[str, object]) -> QuizScore:
    """Score answers against the key.

    Args:
        quiz: The quiz, for its questions and their choices.
        key: Its key (checked against the quiz first).
        answers: Question id → the learner's letter (`read_answers`). Case and surrounding spaces are ignored.

    Returns:
        The score, with the ids of every question that did not count and why.

    Raises:
        BenchtopError: If the key does not match the quiz.
    """
    key.check_against(quiz)
    right = 0
    wrong: list[str] = []
    unanswered: list[str] = []
    invalid: list[str] = []
    for question in quiz.questions:
        value = answers.get(question.id)
        if value is None or (isinstance(value, str) and not value.strip()):
            unanswered.append(question.id)
            continue
        letter = value.strip().lower() if isinstance(value, str) else None
        if letter not in question.choices:
            invalid.append(question.id)
        elif letter == key.answers[question.id].answer:
            right += 1
        else:
            wrong.append(question.id)
    asked = {question.id for question in quiz.questions}
    return QuizScore(
        right=right,
        total=len(quiz.questions),
        wrong=tuple(wrong),
        unanswered=tuple(unanswered),
        invalid=tuple(invalid),
        unknown=tuple(sorted(set(answers) - asked)),
    )
