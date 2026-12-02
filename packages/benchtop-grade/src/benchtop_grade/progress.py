# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Console output for a suite run.

`benchtop_grade` cannot import `benchtop_lab` (the CLI sits above this package), so the theme and the
`NO_COLOR` / `FORCE_COLOR` rules are duplicated from `benchtop_lab.console`. A test locks the two copies
together. Status is a glyph plus a word, in the semantic styles `success`, `warning`, `error`, `muted` and
`accent`. There is no spinner: a bar on a terminal, one line per episode when the output is a pipe or
`NO_COLOR` is set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import IO, TYPE_CHECKING, Final

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID, TextColumn
from rich.theme import Theme

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from benchtop_grade.models import EpisodeRecord, SuiteResult

__all__ = [
    "STATUS_GLYPHS",
    "THEME",
    "ColourSettings",
    "RunProgress",
    "bar_width",
    "colour_settings",
    "format_episode",
    "format_start",
    "format_stopped",
    "format_summary",
    "live_bar",
    "make_console",
]

THEME: Final = Theme(
    {
        "success": "green",
        "warning": "yellow",
        "error": "bold red",
        "muted": "dim",
        "accent": "bold",
    },
    inherit=True,
)
"""Semantic styles. Pair each one with a `STATUS_GLYPHS` glyph and a word; status is never colour alone."""

STATUS_GLYPHS: Final[Mapping[str, str]] = MappingProxyType(
    {"success": "✓", "warning": "▲", "error": "✕", "info": "•"}
)
"""The only glyphs a suite run uses for status (ui-excellence skill §4)."""

_FALSE_WORDS: Final = frozenset({"0", "false", "no", "off"})
_NBSP: Final = "\u00a0"
"""Non-breaking space between a number and its unit (ui-excellence skill §1)."""


@dataclass(frozen=True, slots=True)
class ColourSettings:
    """How a console should style its output.

    Attributes:
        no_color: Strip every ANSI code.
        force_terminal: `True` to style even when not writing to a terminal, `False` to never style, `None` to
            detect a terminal.
    """

    no_color: bool
    force_terminal: bool | None


def colour_settings(env: Mapping[str, str]) -> ColourSettings:
    """Decide colour behaviour from `NO_COLOR` and `FORCE_COLOR`.

    Args:
        env: The environment, usually `os.environ`.

    Returns:
        The settings for a suite-run console. `NO_COLOR` wins over `FORCE_COLOR`. Any non-empty `NO_COLOR`
        removes every ANSI code. `FORCE_COLOR` forces styling unless it is `0`, `false`, `no` or `off`.
    """
    if env.get("NO_COLOR"):
        return ColourSettings(no_color=True, force_terminal=False)
    force = env.get("FORCE_COLOR")
    if force is None or force.strip() == "":
        return ColourSettings(no_color=False, force_terminal=None)
    return ColourSettings(no_color=False, force_terminal=force.strip().lower() not in _FALSE_WORDS)


def make_console(
    file: IO[str] | None = None, *, stderr: bool = False, env: Mapping[str, str] | None = None
) -> Console:
    """Create a console with the Benchtop Lab theme.

    Args:
        file: Stream to write to. Defaults to standard output (or standard error if `stderr` is true).
        stderr: Write to standard error instead of standard output.
        env: Environment to read `NO_COLOR` and `FORCE_COLOR` from. Defaults to `os.environ`.

    Returns:
        A `rich.console.Console`. With `NO_COLOR` set it writes no ANSI codes; otherwise it styles output
        only for terminals (or when `FORCE_COLOR` asks for it).
    """
    settings = colour_settings(os.environ if env is None else env)
    return Console(
        file=file,
        stderr=stderr,
        theme=THEME,
        highlight=False,
        force_terminal=settings.force_terminal,
        no_color=settings.no_color,
        color_system=None if settings.no_color else "auto",
    )


def count(number: int, noun: str) -> str:
    """`number` and `noun`, joined by a non-breaking space, plural unless `number` is 1.

    Examples:
        >>> count(1, "worker") == "1\u00a0worker"
        True
        >>> count(3, "seed") == "3\u00a0seeds"
        True
    """
    return f"{number}{_NBSP}{noun}{'' if number == 1 else 's'}"


def format_start(*, suite_id: str, task: str, episodes: int, workers: int) -> str:
    """One line that says which suite is about to run, for pipes and log files."""
    return f"•  {suite_id}  {task}  {count(episodes, 'episode')}  {count(workers, 'worker')}"


def format_episode(record: EpisodeRecord) -> tuple[str, str]:
    """One finished episode: a glyph, the seed, the outcome in words, the stage and the step count.

    Returns:
        The line and its semantic style (`success` or `error`).
    """
    if record.success:
        mark, style, word = "✓", "success", "succeeded"
    else:
        mark, style, word = "✕", "error", "failed"
    stage = record.stage_reached if record.stage_reached is not None else "no stage"
    text = f"{mark}  seed {record.seed}  {word}  stage {stage}  {count(record.steps, 'step')}"
    return text, style


def format_summary(result: SuiteResult) -> tuple[str, str]:
    """The suite line: successes, the rate and the 95% Wilson interval, each bound to four decimals.

    Returns:
        The line and its semantic style. Every success is `success`, none is `error`, a mix is `accent`.
    """
    if result.successes == result.n:
        mark, style = "✓", "success"
    elif result.successes == 0:
        mark, style = "✕", "error"
    else:
        mark, style = "•", "accent"
    text = (
        f"{mark}  {result.suite_id}  {result.task}  "
        f"{result.successes}/{result.n} succeeded  "
        f"rate {result.rate:.4f}  "
        f"95%{_NBSP}Wilson interval [{result.lb95:.4f}, {result.ub95:.4f}]"
    )
    return text, style


def format_stopped(checkpoint: Path | None, *, finished: int, remaining: int) -> str:
    """The line printed when a run stops before every seed has a record.

    Args:
        checkpoint: The resume file, or `None` when the run kept nothing on disk.
        finished: Episodes already stored.
        remaining: Seeds that still have no record.

    Returns:
        A warning line. It names the checkpoint and says a rerun skips finished seeds.
    """
    counts = f"Stopped after {count(finished, 'episode')}, {count(remaining, 'seed')} left."
    if checkpoint is None:
        return (
            f"▲  {counts} Nothing was written to disk. "
            "Pass a checkpoint path; a rerun with that path skips finished seeds."
        )
    return f"▲  {counts} Checkpoint {checkpoint}. Rerun the same command to skip finished seeds."


def live_bar(console: Console) -> bool:
    """Whether a run draws a live bar: only on a real terminal, and never with `NO_COLOR`.

    `FORCE_COLOR` may colour the plain lines on a pipe, but it never turns a pipe into a live bar: cursor
    moves and carriage returns would end up in a log file.

    Args:
        console: The console the run writes to.

    Returns:
        `True` when the console's stream is a TTY that can redraw a line (`TERM` is not `dumb`) and
        colour is not disabled.
    """
    # `is_terminal` is False when FORCE_COLOR=0 asks for plain output on a real terminal; TERM=dumb
    # cannot redraw a line in place.
    if console.no_color or not console.is_terminal or console.is_dumb_terminal:
        return False
    isatty = getattr(console.file, "isatty", None)
    try:
        return bool(isatty()) if callable(isatty) else False
    except (OSError, ValueError):  # a closed or detached stream
        return False


def bar_width(columns: int) -> int:
    """The bar's width in cells for a terminal `columns` wide: a quarter of it, between 10 and 40."""
    return max(10, min(40, columns // 4))


class RunProgress:
    """Progress for one `SuiteRunner.run` call.

    On a terminal this is a transient bar (how many episodes are done, how many succeeded). On a pipe, or
    when `NO_COLOR` is set, it prints one line per episode and a summary at the end. `enabled=False` prints
    nothing.

    Args:
        console: Where to write.
        enabled: Whether this run should print progress.
        total: Episodes in the plan.
        completed: Episodes already stored when this call started.
        successes: How many of those stored episodes succeeded.
        suite_id: Rubric suite id, shown on the bar and the summary.
        task: Task name.
        workers: Worker processes this call will use. Shown on the plain-text start line.
    """

    def __init__(
        self,
        console: Console,
        *,
        enabled: bool,
        total: int,
        completed: int,
        successes: int,
        suite_id: str,
        task: str,
        workers: int,
    ) -> None:
        self.console = console
        self.enabled = enabled
        self.total = total
        self.completed = completed
        self.successes = successes
        self.suite_id = suite_id
        self.task_name = task
        self.workers = workers
        self._progress: Progress | None = None
        self._task: TaskID | None = None

    def __enter__(self) -> RunProgress:
        if not self.enabled:
            return self
        if live_bar(self.console):
            self._progress = Progress(
                TextColumn("{task.description}", markup=False),
                BarColumn(
                    bar_width=bar_width(self.console.width),
                    style="muted",
                    complete_style="success",
                    finished_style="success",
                ),
                MofNCompleteColumn(),
                console=self.console,
                transient=True,
                expand=False,
            )
            self._progress.start()
            self._task = self._progress.add_task(
                self._description(), total=self.total, completed=self.completed
            )
            return self
        self.console.print(
            format_start(
                suite_id=self.suite_id, task=self.task_name, episodes=self.total, workers=self.workers
            ),
            style="accent",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop()

    def episode(self, record: EpisodeRecord) -> None:
        """Count one finished episode and show it.

        Args:
            record: The episode just stored.
        """
        if not self.enabled:
            return
        self.completed += 1
        if record.success:
            self.successes += 1
        progress = self._progress
        task = self._task
        if progress is not None and task is not None:
            progress.update(task, completed=self.completed, description=self._description())
            return
        text, style = format_episode(record)
        self.console.print(text, style=style, markup=False, highlight=False, soft_wrap=True)

    def summary(self, result: SuiteResult) -> None:
        """Print the suite's rate and Wilson interval.

        Args:
            result: The finished suite.
        """
        if not self.enabled:
            return
        self._stop()
        text, style = format_summary(result)
        self.console.print(text, style=style, markup=False, highlight=False, soft_wrap=True)

    def stopped(self, checkpoint: Path | None, remaining: int) -> None:
        """Print where a partial run can be resumed.

        Args:
            checkpoint: The resume file, or `None`.
            remaining: Seeds that still have no record.
        """
        if not self.enabled:
            return
        self._stop()
        self.console.print(
            format_stopped(checkpoint, finished=self.completed, remaining=remaining),
            style="warning",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    def _description(self) -> str:
        failures = self.completed - self.successes
        return (
            f"{self.suite_id}  {self.task_name}  "
            f"✓{_NBSP}{self.successes} succeeded  ✕{_NBSP}{failures} failed"
        )

    def _stop(self) -> None:
        progress = self._progress
        if progress is None:
            return
        self._progress = None
        self._task = None
        progress.stop()
