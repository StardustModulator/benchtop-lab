# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0's checker: measure the seven checks of `projects/p0_setup/rubric.yaml` from a hand-in.

| Check | Measured from |
| --- | --- |
| `doctor_failures` | required checks with status `fail` in `outputs/doctor.json` (`benchtop doctor --json`) |
| `dataset_episodes` | episodes in `outputs/reach-teleop` (the dataset doctor's count of the data files) |
| `dataset_by_hand` | its episodes whose recording log input is `keyboard` or `gamepad` |
| `dataset_errors` | error-level findings of `benchtop data check` on the dataset |
| `dataset_score` | that check's score out of 100 |
| `quiz_score` | percent of `outputs/quiz.json` answers that match the project's `quiz-key.yaml` |
| `replay_steps` | ticks in the cadence summary LeRobot prints at the end of `outputs/replay.log` |

The dataset doctor runs exactly as `benchtop data check outputs/reach-teleop` does with its defaults, so the
score here is the score the learner saw. Every value that cannot be measured says why and what to run.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured, Measurement

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_data import DoctorReport

__all__ = [
    "BY_HAND_INPUTS",
    "DATASET",
    "DOCTOR",
    "QUIZ_ANSWERS",
    "REPLAY_LOG",
    "TASK",
    "doctor_failures",
    "measure",
    "measure_dataset",
    "quiz_score",
    "replay_steps",
]

DOCTOR: Final = "outputs/doctor.json"
DATASET: Final = "outputs/reach-teleop"
REPLAY_LOG: Final = "outputs/replay.log"
QUIZ_ANSWERS: Final = "outputs/quiz.json"
QUIZ: Final = "quiz.yaml"
QUIZ_KEY: Final = "quiz-key.yaml"
TASK: Final = "reach"
BY_HAND_INPUTS: Final = frozenset({"keyboard", "gamepad"})
"""Recording-log inputs a person drives (`script` is a key script replayed by the program)."""
MAX_LOG_BYTES: Final = 64 * 1024 * 1024
MAX_JSON_BYTES: Final = 16 * 1024 * 1024
_CADENCE: Final = re.compile(r"Cadence summary\b[^\n]*?:\s*(?P<ticks>\d+) ticks")
_WHOLE_RUN: Final = "whole run"


def _read(path: Path, limit: int) -> str:
    """A UTF-8 text file of at most `limit` bytes (invalid bytes replaced), read from one open handle."""
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        msg = f"{path.name} is more than the {limit:,} bytes this checker reads"
        raise ValueError(msg)
    return data.decode("utf-8", errors="replace")


def _say(error: BenchtopError) -> str:
    """A grader error as one detail: what happened, then the next step."""
    return f"{error.what} Next: {error.fix}" if error.fix else error.what


def doctor_failures(hand_in: Path) -> Measured:
    """Count the required `benchtop doctor` checks that failed, from `outputs/doctor.json`."""
    path = hand_in / DOCTOR
    rerun = "Run `uv run benchtop doctor --json > outputs/doctor.json` in the project folder."
    if not path.is_file():
        return Measured("doctor_failures", None, f"no `{DOCTOR}`. {rerun}")
    try:
        data = json.loads(_read(path, MAX_JSON_BYTES))
    except (OSError, ValueError, RecursionError) as error:
        return Measured("doctor_failures", None, f"`{DOCTOR}` is not readable JSON ({error}). {rerun}")
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not all(
        isinstance(item, dict)
        and isinstance(item.get("status"), str)
        and isinstance(item.get("required"), bool)
        for item in results
    ):
        return Measured(
            "doctor_failures", None, f"`{DOCTOR}` is not the output of `benchtop doctor --json`. {rerun}"
        )
    required = [item for item in results if item["required"]]
    failed = sorted(str(item.get("id", "?")) for item in required if item["status"] == "fail")
    if not required:
        return Measured("doctor_failures", None, f"`{DOCTOR}` lists no required checks. {rerun}")
    named = f": {', '.join(failed)}" if failed else ""
    detail = f"{len(failed)} of {len(required)} required checks failed in `{DOCTOR}`{named}"
    return Measured("doctor_failures", float(len(failed)), detail)


def _recording_log(dataset: Path) -> tuple[dict[str, object] | None, str]:
    from benchtop_lab.data.workspace import RECORDING_LOG  # noqa: PLC0415

    path = dataset / RECORDING_LOG
    if not path.is_file():
        return (
            None,
            f"`{DATASET}` has no recording log (`{RECORDING_LOG.as_posix()}`): "
            "record it with `benchtop teleop`",
        )
    try:
        data = json.loads(_read(path, MAX_JSON_BYTES))
    except (OSError, ValueError, RecursionError) as error:
        return None, f"its recording log is not readable JSON ({error})"
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        return None, "its recording log lists no episodes"
    return data, ""


def _by_hand(log: dict[str, object] | None, why: str, episodes: int) -> Measured:
    if log is None:
        return Measured("dataset_by_hand", 0.0, f"0 episodes driven by hand: {why}")
    entries = log["episodes"]
    assert isinstance(entries, list)  # noqa: S101  (checked by _recording_log)
    inputs = [
        str(entry["input"]) if isinstance(entry, dict) and entry.get("input") is not None else "unknown"
        for entry in entries
    ]
    if len(inputs) != episodes:
        detail = (
            f"0 counted: the recording log lists {len(inputs)} episodes but the dataset holds {episodes} "
            "(episodes were added, removed or merged after recording); record the hand-in in one folder"
        )
        return Measured("dataset_by_hand", 0.0, detail)
    # With `--input auto` and a gamepad plugged in, both sources are open: the log says `keyboard+gamepad`.
    by_hand = sum(1 for kind in inputs if set(kind.split("+")) <= BY_HAND_INPUTS)
    kinds = ", ".join(f"{inputs.count(kind)} {kind}" for kind in sorted(set(inputs)))
    return Measured("dataset_by_hand", float(by_hand), f"{by_hand} of {episodes} episodes by hand ({kinds})")


def _diagnose(dataset: Path) -> DoctorReport:
    from benchtop_data import DoctorConfig, diagnose  # noqa: PLC0415
    from benchtop_lab.data.commands import with_recorded_area  # noqa: PLC0415

    config, _ = with_recorded_area(DoctorConfig(), str(dataset), None, None)
    return diagnose(dataset, config=config)


def measure_dataset(hand_in: Path) -> tuple[Measured, ...]:
    """Measure `dataset_episodes`, `dataset_by_hand`, `dataset_errors` and `dataset_score`."""
    from benchtop_data import Severity  # noqa: PLC0415

    dataset = hand_in / DATASET
    ids = ("dataset_episodes", "dataset_by_hand", "dataset_errors", "dataset_score")
    if not dataset.is_dir():
        why = f"no dataset at `{DATASET}`: record it with `uv run benchtop teleop reach --out {DATASET}`"
        return tuple(Measured(check, None, why) for check in ids)
    log, why = _recording_log(dataset)
    try:
        report = _diagnose(dataset)
    except BenchtopError as error:
        reason = f"`benchtop data check {DATASET}` could not read it: {_say(error)}"
        return tuple(Measured(check, None, reason) for check in ids)
    episodes = report.dataset.n_episodes
    config = log.get("config") if log is not None else None
    task = config.get("task") if isinstance(config, dict) else None
    if log is None or task != TASK:
        # Only the recording log says which task the episodes are of; without it any dataset would count.
        said = (
            f"its recording log says task `{task}`" if task is not None else "its recording log names no task"
        )
        detail = f"0 counted: {why if log is None else said}, and P0 asks for episodes of `{TASK}`"
        counted = Measured("dataset_episodes", 0.0, detail)
    else:
        counted = Measured("dataset_episodes", float(episodes), f"{episodes} episodes in `{DATASET}`")
    errors = sorted({finding.check_id for finding in report.findings if finding.severity is Severity.ERROR})
    n_errors = sum(finding.severity is Severity.ERROR for finding in report.findings)
    named = f" ({', '.join(errors)})" if errors else ""
    found = Measured("dataset_errors", float(n_errors), f"{n_errors} error-level findings{named}")
    if report.score is None:
        score = Measured("dataset_score", None, "the dataset doctor ran no check, so there is no score")
    else:
        score = Measured(
            "dataset_score", float(report.score), f"`benchtop data check` scored {report.score}/100"
        )
    return counted, _by_hand(log, why, episodes), found, score


def quiz_score(project: Path, hand_in: Path) -> Measured:
    """Score `outputs/quiz.json` against the project's quiz key, in percent."""
    from benchtop_grade.quiz import load_quiz, load_quiz_key, read_answers, score_answers  # noqa: PLC0415

    path = hand_in / QUIZ_ANSWERS
    if not path.is_file():
        return Measured("quiz_score", None, f"no `{QUIZ_ANSWERS}`: answer the quiz in chapter 7")
    try:
        score = score_answers(
            load_quiz(project / QUIZ), load_quiz_key(project / QUIZ_KEY), read_answers(path)
        )
    except BenchtopError as error:
        return Measured("quiz_score", None, _say(error))
    parts = [f"{score.right} of {score.total} right"]
    for label, ids in (
        ("wrong", score.wrong),
        ("unanswered", score.unanswered),
        ("not a choice", score.invalid),
        ("not a question", score.unknown),
    ):
        if ids:
            parts.append(f"{label}: {', '.join(ids)}")
    return Measured("quiz_score", round(score.percent, 2), "; ".join(parts))


def replay_steps(hand_in: Path) -> Measured:
    """The ticks of the whole-run cadence summary `lerobot-replay` printed at the end of its log."""
    path = hand_in / REPLAY_LOG
    rerun = "rerun chapter 6's `lerobot-replay` command with `2>&1 | tee outputs/replay.log`"
    if not path.is_file():
        return Measured("replay_steps", None, f"no `{REPLAY_LOG}`: {rerun}")
    try:
        text = _read(path, MAX_LOG_BYTES)
    except (OSError, ValueError) as error:
        return Measured("replay_steps", None, f"`{REPLAY_LOG}` is not readable ({error})")
    matches = list(_CADENCE.finditer(text))
    whole = [match for match in matches if _WHOLE_RUN in match.group(0)] or matches
    if not whole:
        detail = f"0: `{REPLAY_LOG}` has no cadence summary, so the replay did not finish; {rerun}"
        return Measured("replay_steps", 0.0, detail)
    ticks = int(whole[-1]["ticks"])
    return Measured("replay_steps", float(ticks), f"{ticks} actions sent, from the cadence summary")


def measure(project: Path, hand_in: Path) -> Measurement:
    """Measure every P0 check from a hand-in.

    Args:
        project: The project folder (`projects/p0_setup`), which holds the quiz and its key.
        hand_in: The folder with `outputs/` (the project folder when learners grade their own work).

    Returns:
        The seven checks in the rubric's order; a value is `None` when it could not be measured.
    """
    episodes, by_hand, errors, score = measure_dataset(hand_in)
    return Measurement(
        (
            doctor_failures(hand_in),
            episodes,
            by_hand,
            errors,
            score,
            quiz_score(project, hand_in),
            replay_steps(hand_in),
        )
    )
