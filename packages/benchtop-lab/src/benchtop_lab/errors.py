# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Errors on the command line: what happened, the likely cause and the next step (ARCHITECTURE §8).

Every command reports a problem through `fail` (or by raising `benchtop_core.errors.BenchtopError`, which the
root command prints the same way). Both require a cause and a next step, so an error without them does not
type-check. Errors go to standard error as three lines:

```text
✕ Unknown --region 'middle'.
  Cause: Episodes start in one of two regions: in_distribution or extrapolation.
  Next: benchtop demo reach --region in_distribution
```

An exception nobody expected (a bug, or a broken installation) is caught once, in `main`, by
`unexpected_errors`: it prints the same three lines with a bug-report pointer instead of a traceback, and
exits with status 70 (`EX_SOFTWARE`). Set `BENCHTOP_DEBUG=1` to see the traceback.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Final, NoReturn

import typer
from rich.console import Console
from rich.markup import escape

from benchtop_core.errors import BenchtopError
from benchtop_lab.console import STATUS_GLYPHS, make_console

__all__ = [
    "DEBUG_ENV",
    "EXIT_BUG",
    "EXIT_ERROR",
    "ISSUES_URL",
    "fail",
    "print_error",
    "report",
    "unexpected_errors",
]

EXIT_ERROR: Final = 1
"""Exit status of a command that stopped on an error a learner can fix."""

EXIT_BUG: Final = 70
"""Exit status of a command that stopped on an unexpected error (`EX_SOFTWARE` from BSD `sysexits.h`)."""

DEBUG_ENV: Final = "BENCHTOP_DEBUG"
"""Set to a non-empty value other than `0` to let unexpected errors raise with their traceback."""

ISSUES_URL: Final = "https://github.com/StardustModulator/benchtop-lab/issues"


def _glyph(console: Console) -> str:
    return STATUS_GLYPHS["error"] if console.encoding.lower().startswith("utf") else "x"


def print_error(what: str, *, cause: str, fix: str, console: Console | None = None) -> None:
    """Print an error as three lines: what happened, the likely cause and the next step.

    Args:
        what: What happened, in one sentence.
        cause: The most likely cause.
        fix: The next command to run or step to take.
        console: Where to print; standard error by default.
    """
    out = console or make_console(stderr=True)
    out.print(f"[error]{_glyph(out)} {escape(what)}[/error]", soft_wrap=True)
    out.print(f"  [muted]Cause:[/muted] {escape(cause)}", soft_wrap=True)
    out.print(f"  [muted]Next:[/muted] {escape(fix)}", soft_wrap=True)


def fail(what: str, *, cause: str, fix: str, code: int = EXIT_ERROR) -> NoReturn:
    """Print an error (what happened, the likely cause, the next step) to standard error and exit.

    Args:
        what: What happened, in one sentence.
        cause: The most likely cause.
        fix: The next command to run or step to take.
        code: Exit status; 1 by default, 2 for a command line that cannot run.

    Raises:
        typer.Exit: Always, with `code`.
    """
    print_error(what, cause=cause, fix=fix)
    raise typer.Exit(code)


def report(error: BenchtopError, *, code: int = EXIT_ERROR) -> NoReturn:
    """Print a `BenchtopError` the way `fail` prints errors, and exit.

    Args:
        error: The error to show.
        code: Exit status.

    Raises:
        typer.Exit: Always, with `code`.
    """
    fail(error.what, cause=error.cause, fix=error.fix, code=code)


def _debug(env: Mapping[str, str]) -> bool:
    return env.get(DEBUG_ENV, "").strip().lower() not in {"", "0", "false", "no", "off"}


@contextmanager
def unexpected_errors(env: Mapping[str, str]) -> Iterator[None]:
    """Turn an exception nobody planned for into a short report with a next step, instead of a traceback.

    Args:
        env: The environment, usually `os.environ`; `BENCHTOP_DEBUG` there lets the exception through.

    Yields:
        Nothing; wrap the call to the app.

    Raises:
        SystemExit: With `EXIT_BUG` when an unexpected exception was caught (or `EXIT_ERROR` for a
            `BenchtopError` raised outside a command).
    """
    try:
        yield
    except BenchtopError as error:  # raised outside a command (the root group handles the rest)
        if _debug(env):
            raise
        print_error(error.what, cause=error.cause, fix=error.fix)
        raise SystemExit(EXIT_ERROR) from None
    except Exception as error:
        if _debug(env):
            raise
        name = type(error).__name__
        detail = " ".join(str(error).split()) or "no message"
        print_error(
            f"The command stopped on an unexpected error: {name}: {detail}",
            cause="A bug in Benchtop Lab, or an installation that is missing a piece.",
            fix=(
                f"run `benchtop doctor`; if it passes, run the command again with {DEBUG_ENV}=1 and report "
                f"the traceback at {ISSUES_URL}"
            ),
        )
        raise SystemExit(EXIT_BUG) from None
