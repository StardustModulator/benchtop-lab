# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and write `real-eval.json` safely: atomic saves after every trial, and loads that explain refusals."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from benchtop_core.errors import BenchtopError
from benchtop_real.evaluation.models import RealEvalLog

__all__ = ["LOG_FILE", "MARKDOWN_FILE", "load_log", "save_log", "write_text"]

LOG_FILE: Final = "real-eval.json"
MARKDOWN_FILE: Final = "real-eval.md"


def write_text(path: Path, text: str) -> None:
    """Write `text` to `path` atomically: a crash mid-write leaves the old file, never half a file."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def save_log(log: RealEvalLog, path: Path) -> None:
    """Save the log as two-space JSON (atomically, see `write_text`)."""
    write_text(path, log.model_dump_json(indent=2) + "\n")


def load_log(path: Path) -> RealEvalLog:
    """Load a log, checking its trials against the plan and its summary against the trials.

    Raises:
        BenchtopError: If the file cannot be read or is not a valid log (the message names the first problem).
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise BenchtopError(
            f"Cannot read the evaluation log {path}.",
            cause=str(getattr(error, "strerror", None) or error),
            fix="Check the path given with --out, or start a new evaluation in an empty folder.",
        ) from error
    try:
        return RealEvalLog.model_validate_json(text)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the document"
        raise BenchtopError(
            f"{path} is not a valid real evaluation log: {where}: {first['msg']}.",
            cause="The file was edited by hand, cut off, or written by another tool. Logs are checked on "
            "load so an edited number cannot change a result.",
            fix="Restore the file from your copy, or start a new evaluation in an empty --out folder.",
        ) from error
