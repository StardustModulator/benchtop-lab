# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The terminal side of `benchtop real eval`: the per-trial questions and the closing summary.

`TerminalRecorder` implements `benchtop_real.evaluation.Recorder` on a Rich console. Each trial says where to
place the object and asks for the outcome, then (for a failure) the category, a note and the video path; an
answer it cannot read is asked again with the accepted answers. `q` stops after the last saved trial; end of
input (Ctrl-D, a closed pipe) does the same. Status is never colour alone: outcomes carry a glyph and a word,
and `NO_COLOR` or a pipe gives plain text.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape
from rich.table import Table

from benchtop_lab.console import STATUS_GLYPHS
from benchtop_real.evaluation import (
    CATEGORY_INFO,
    FAILURE_CATEGORIES,
    RESET_STEPS,
    ZONES,
    TrialEntry,
    headline,
    index_ranges,
    parse_category,
    parse_outcome,
    pass_bar,
)
from benchtop_real.evaluation.models import MAX_NOTE, MAX_VIDEO

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_real.evaluation import FailureCategory, Outcome, RealEvalLog, TrialStep

__all__ = ["TerminalRecorder", "print_intro", "print_summary"]

_STOP = "q"


class _Stopped(Exception):  # noqa: N818  (control flow, not an error)
    """The person stopped (typed `q` or closed the input)."""


class TerminalRecorder:
    """Asks the person at the terminal about each trial."""

    def __init__(self, console: Console, folder: Path) -> None:
        """Prompt on `console`; video paths are relative to `folder` (the log's folder, `--out`)."""
        self.console = console
        self.folder = folder

    def _ask(self, prompt: str) -> str:
        try:
            return self.console.input(prompt)
        except EOFError:
            self.console.print()
            raise _Stopped from None

    def trial(self, step: TrialStep) -> TrialEntry | None:
        """Ask about one trial; `None` when the person stops."""
        console = self.console
        console.print()
        console.print(
            f"[accent]Trial {step.index} of {step.total}[/accent] [muted]·[/muted] zone "
            f"[accent]{step.zone.id}[/accent] ({step.zone.name}) [muted]· {step.successes} "
            f"success{'es' if step.successes != 1 else ''} so far[/muted]"
        )
        console.print(
            f"  Reset, place the object on the {step.zone.id} cross, start the video, then run the policy "
            f"(time limit {step.time_limit:g} s)."
        )
        try:
            outcome = self._outcome()
            category = self._category() if outcome == "failure" else None
            note = self._note(required=category == "other")
            video = self._video(step.video)
        except _Stopped:
            return None
        return TrialEntry(outcome=outcome, failure_category=category, note=note, video=video)

    def _outcome(self) -> Outcome:
        while True:
            answer = self._ask("  Outcome: s success, f failure (q stops and saves): ")
            if answer.strip().lower() == _STOP:
                raise _Stopped
            outcome = parse_outcome(answer)
            if outcome is not None:
                return outcome
            self.console.print("  [warning]Type s for a success or f for a failure (q to stop).[/warning]")

    def _category(self) -> FailureCategory:
        listing = Table.grid(padding=(0, 1))
        listing.add_column(justify="right", width=4, no_wrap=True)
        listing.add_column(no_wrap=True)
        listing.add_column(style="muted", overflow="fold")
        for number, listed in enumerate(FAILURE_CATEGORIES, start=1):
            info = CATEGORY_INFO[listed]
            listing.add_row(f"{number}", escape(info.title), escape(info.summary))
        self.console.print("  What went wrong?")
        self.console.print(listing)
        while True:
            answer = self._ask(f"  Category (1–{len(FAILURE_CATEGORIES)}): ")
            if answer.strip().lower() == _STOP:
                raise _Stopped
            chosen = parse_category(answer)
            if chosen is not None:
                return chosen
            self.console.print(
                f"  [warning]Type a number from 1 to {len(FAILURE_CATEGORIES)} "
                "(or the category's name).[/warning]"
            )

    def _note(self, *, required: bool) -> str:
        prompt = "  Note (what happened): " if required else "  Note (optional, Enter to skip): "
        while True:
            note = " ".join(self._ask(prompt).split())
            if note.lower() == _STOP:
                raise _Stopped
            if len(note) > MAX_NOTE:
                self.console.print(f"  [warning]Keep the note under {MAX_NOTE} characters.[/warning]")
            elif required and not note:
                self.console.print("  [warning]'Other' needs a note saying what happened.[/warning]")
            else:
                return note

    def _video(self, suggested: str | None) -> str | None:
        hint = f" [{suggested}]" if suggested else ""
        accept = "Enter accepts it, " if suggested else "Enter for none, "
        where = escape(str(self.folder))
        prompt = f"  Video{escape(hint)} ({accept}- for none, or a path relative to {where}): "
        while True:
            answer = self._ask(prompt).strip()
            if answer.lower() == _STOP:
                raise _Stopped
            if answer == "-" or not (answer or suggested):
                return None
            video = self._stored(answer) if answer else suggested
            if video is None:
                continue
            path = Path(video)
            if not (path if path.is_absolute() else self.folder / path).is_file():
                self.console.print(
                    f"  [muted]{STATUS_GLYPHS['info']} No file at {escape(video)} yet; copy the video there "
                    "before you hand the log in.[/muted]"
                )
            return video

    def _stored(self, answer: str) -> str | None:
        """How a typed path is stored: relative to the log's folder when inside it; `None` to ask again."""
        path = Path(answer).expanduser()
        if len(answer) > MAX_VIDEO or len(str(path)) > MAX_VIDEO:
            self.console.print(f"  [warning]Keep the path under {MAX_VIDEO} characters.[/warning]")
            return None
        if not path.is_absolute():
            return path.as_posix()
        try:
            return path.resolve().relative_to(self.folder.resolve()).as_posix()
        except ValueError:
            self.console.print(
                f"  [warning]{STATUS_GLYPHS['warning']} That video is outside {escape(str(self.folder))}: "
                "the log will show its full path (with your user name). Copy it into the folder to keep "
                "the log portable.[/warning]"
            )
            return path.as_posix()


def print_intro(log: RealEvalLog, console: Console) -> None:
    """Explain the protocol before the first remaining trial."""
    protocol = log.protocol
    done = len(log.trials)
    console.print(
        f"[accent]Real evaluation[/accent] of {escape(protocol.policy)} on {escape(protocol.task)}: "
        f"{protocol.trials} trials on the grid mat ({protocol.mat}), zones in a planned order (seed "
        f"{protocol.seed})."
    )
    if done:
        console.print(f"Resuming after trial {done}; trials 1–{done} are already saved.")
    console.print(
        "Run the policy with your own tools (for example lerobot-record with --policy.path), one run per "
        "trial. This logger never moves or reads the arm. Keep a hand near the follower's power switch."
    )
    console.print("[muted]Before every trial:[/muted]")
    for number, text in enumerate(RESET_STEPS, start=1):
        console.print(f"  {number}. {escape(text)}")
    console.print(
        "[muted]A success needs the task's full success condition at the end, with nobody touching the arm "
        "or the object. After each trial the log is saved; q stops, and --resume continues later.[/muted]"
    )


def _zone_table(log: RealEvalLog) -> Table:
    table = Table(box=None, pad_edge=False, show_header=True, header_style="muted", padding=(0, 2, 0, 0))
    table.add_column("")
    for name in ("left", "centre", "right"):
        table.add_column(name, justify="right")
    for row, name in reversed(list(enumerate(("near", "middle", "far")))):
        cells = []
        for item in ZONES[row * 3 : row * 3 + 3]:
            cell = log.summary.zone_map[item.id]
            cells.append(f"{item.id} " + ("–" if cell.trials == 0 else f"{cell.successes}/{cell.trials}"))
        table.add_row(f"[muted]{name}[/muted]", *cells)
    return table


def print_summary(
    log: RealEvalLog, console: Console, files: Sequence[Path] = (), *, missing: Sequence[int] = ()
) -> None:
    """Print the result: the count and interval, the zones (robot at the bottom), the failures, the files."""
    console.print()
    complete = log.complete
    glyph, style = ("success", "success") if complete else ("warning", "warning")
    state = "complete" if complete else f"{len(log.trials)} of {log.protocol.trials} trials"
    console.print(f"[{style}]{STATUS_GLYPHS[glyph]} Real evaluation {state}[/{style}]")
    console.print(escape(headline(log)))
    bar = pass_bar(log)
    if bar is not None:
        status, line = bar
        word, glyph, style = {
            "met": ("met", "success", "success"),
            "not_met": ("not met", "error", "error"),
            "provisional": ("provisional", "warning", "warning"),
        }[status]
        console.print(
            f"[muted]P8 Pass bar:[/muted] {escape(line)} [{style}]{STATUS_GLYPHS[glyph]} {word}[/{style}]"
        )
    if log.trials:
        console.print()
        console.print("[muted]Successes by zone (robot base below the near row):[/muted]")
        console.print(_zone_table(log))
    if log.summary.failure_categories:
        console.print()
        failures = ", ".join(
            f"{CATEGORY_INFO[category].title} {count}"
            for category, count in log.summary.failure_categories.items()
        )
        console.print(f"[muted]Failures:[/muted] {escape(failures)}")
    if missing:
        trials = "trials" if len(missing) > 1 else "trial"
        console.print(
            f"[warning]{STATUS_GLYPHS['warning']} No video file yet for {trials} {index_ranges(missing)}: "
            "copy the videos to the paths in the log.[/warning]"
        )
    if not complete:
        console.print(
            "[muted]Next:[/muted] run benchtop real eval --resume with the same --out (the plan and the "
            "trials so far are in the log)."
        )
    for path in files:
        console.print(f"[muted]Wrote[/muted] {escape(str(path))}")
