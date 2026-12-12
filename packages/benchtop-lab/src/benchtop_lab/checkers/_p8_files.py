# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Where P8's checker finds a hand-in's files, and how it reads them safely (ADR-065).

Every file is read only when it resolves (symlinks followed) to a place inside the hand-in, so one submission
of a `--batch` cannot point at another's files, and JSON files are read up to `MAX_JSON_BYTES`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_core.errors import BenchtopError

CALIB_REPORT: Final = "outputs/calib-check/calib-check.json"
REAL_DATASET: Final = "outputs/real-dataset"
DOCTOR_REPORT: Final = "outputs/real-dataset-doctor/doctor-report.json"
EVAL_LOG: Final = "outputs/real-eval/real-eval.json"
SIM_GRADE: Final = "outputs/sim-grade/results.json"
MAX_JSON_BYTES: Final = 64 * 1024 * 1024
"""The largest JSON file the checker reads (calibration report, evaluation log, doctor report, sim grade)."""

CALIB_COMMAND: Final = (
    "uv run benchtop real calib-check --follower-port <port> --follower-id <id> --leader-port <port> "
    "--leader-id <id> --out outputs/calib-check"
)
EVAL_COMMAND: Final = "uv run benchtop real eval --resume --checks checks.json --out outputs/real-eval"
DOCTOR_COMMAND: Final = f"uv run benchtop data check {REAL_DATASET} --video --out outputs/real-dataset-doctor"


def resolved_inside(hand_in: Path, path: Path) -> Path | None:
    """`path` with symlinks resolved when that lies inside the hand-in, else `None`.

    A path that cannot be resolved (a symlink loop, a NUL character, a name the system refuses) is `None` too.
    """
    try:
        target = path.resolve()
        root = hand_in.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return target if target.is_relative_to(root) else None


def read_text(hand_in: Path, relative: str) -> str:
    """A UTF-8 file of the hand-in, at most `MAX_JSON_BYTES`, read from one open handle.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If it lies outside the hand-in or is too large.
        OSError: If it cannot be read.
    """
    path = hand_in / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    target = resolved_inside(hand_in, path)
    if target is None:
        msg = f"it points outside your hand-in; put the file itself at `{relative}`"
        raise ValueError(msg)
    with target.open("rb") as handle:
        data = handle.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        msg = f"it is more than the {MAX_JSON_BYTES:,} bytes this checker reads"
        raise ValueError(msg)
    return data.decode("utf-8", errors="replace")


def first_error(error: Exception) -> str:
    """The first problem of a validation error, or the error itself."""
    from pydantic import ValidationError  # noqa: PLC0415

    if isinstance(error, ValidationError):
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the document"
        return f"{where}: {first['msg']}"
    return str(error)


def say(error: BenchtopError) -> str:
    """A Benchtop error as one sentence: what happened and why (the next step is the checker's own)."""
    return f"{error.what} {error.cause}" if error.cause else error.what


def scrub(text: str, hand_in: Path) -> str:
    """`text` with the hand-in's absolute path made relative, so no report shows a home folder."""
    for root in sorted({str(hand_in.absolute()), str(_resolved(hand_in))}, key=len, reverse=True):
        text = text.replace(f"{root}/", "").replace(root, ".")
    return text


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):  # pragma: no cover  (the hand-in folder itself resolves)
        return path.absolute()
