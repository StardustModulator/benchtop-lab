# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The terminal side of `benchtop real calib-check`: the person's prompts and the result table.

`TerminalOperator` implements `benchtop_real.calib.Operator` on a Rich console: one block per pose (what to
do, the pose's joint targets as a guide, why it is asked again), and Enter to read. Status is never colour
alone: every verdict carries a glyph and a word, and `NO_COLOR` or a pipe gives plain text.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.markup import escape
from rich.table import Table

from benchtop_lab.console import STATUS_GLYPHS
from benchtop_real.calib.report import (
    magnitude,
    signed,
    status_label,
    summary_line,
    target_text,
    threshold_text,
)
from benchtop_sim.so101 import JOINTS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from rich.console import Console

    from benchtop_real.calib import CalibCheckReport, PoseStep

__all__ = ["TerminalOperator", "print_report"]

_UNITS = {joint: ("percent" if joint == "gripper" else "deg") for joint in JOINTS}


class TerminalOperator:
    """Asks the person at the terminal; end of input (Ctrl-D, a closed pipe) means stop."""

    def __init__(self, console: Console) -> None:
        """Prompt on `console`."""
        self.console = console

    def _ask(self, prompt: str) -> str | None:
        try:
            return self.console.input(prompt)
        except EOFError:
            self.console.print()
            return None

    def checklist(self, items: Sequence[str]) -> bool:
        """Print the safety checklist; only `yes` goes on."""
        console = self.console
        console.print()
        console.print(
            f"[warning]{STATUS_GLYPHS['warning']} Safety checklist: the follower will move[/warning]"
        )
        listing = Table.grid(padding=(0, 1))
        listing.add_column(justify="right", width=4, no_wrap=True)
        listing.add_column(overflow="fold")
        for number, item in enumerate(items, start=1):
            listing.add_row(f"{number}.", escape(item))  # wrapped lines hang under the text, not the number
        console.print(listing)
        answer = self._ask('Type "yes" if every item is true (anything else stops): ')
        return answer is not None and answer.strip().lower() == "yes"

    def pose(self, step: PoseStep) -> bool:
        """Describe the pose and wait for Enter; `q` stops."""
        console = self.console
        console.print()
        console.print(
            f"[accent]Pose {step.index} of {step.total}[/accent] [muted]·[/muted] {escape(step.pose.name)}"
        )
        if step.problem:
            console.print(f"[warning]{STATUS_GLYPHS['warning']} {escape(step.problem)}[/warning]")
        if step.mode == "passive":
            console.print(
                "  Move both arms by hand into this pose, side by side, matching each joint by eye."
            )
        else:
            console.print("  The follower is holding this pose. Move the leader by hand until it matches it.")
        console.print(f"  {escape(step.pose.instruction)}")
        guide = ", ".join(
            f"{joint} {target_text(value, _UNITS[joint])}"
            for joint, value in zip(JOINTS, step.pose.target, strict=True)
        )
        console.print(f"  [muted]Targets (a guide only): {escape(guide)}[/muted]")
        answer = self._ask("  Press Enter to read both arms, or q and Enter to stop: ")
        return answer is not None and not answer.strip().lower().startswith("q")

    def support_arm(self) -> None:
        """Ask the person to hold the follower before its torque goes off."""
        self.console.print()
        self.console.print(
            f"[warning]{STATUS_GLYPHS['warning']} Hold the follower now: its torque goes off next and it "
            "will go limp.[/warning]"
        )
        self._ask("  Press Enter when you are holding it: ")


def print_report(report: CalibCheckReport, console: Console, files: Sequence[Path] = ()) -> None:
    """Print the verdict, the per-joint table, notes and where the report files are."""
    verdict_style = "success" if report.verdict == "pass" else "error"
    console.print()
    rehearsal = " [muted](rehearsal: simulated arms)[/muted]" if report.rehearsal else ""
    console.print(
        f"[{verdict_style}]{escape(status_label(report.verdict))}[/{verdict_style}] "
        f"[accent]Calibration check[/accent] [muted]·[/muted] {report.mode} mode, {len(report.poses)} poses"
        f"{rehearsal}"
    )
    console.print(escape(summary_line(report)), soft_wrap=False)
    table = Table(box=None, pad_edge=False, header_style="muted", padding=(0, 2, 0, 0))
    table.add_column("Joint")
    table.add_column("Mean offset", justify="right")
    table.add_column("Largest", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("Worst pose")
    table.add_column("Status")
    for result in report.joints:
        style = "success" if result.status == "pass" else "error"
        table.add_row(
            result.joint,
            signed(result.mean_offset, result.unit),
            magnitude(result.max_abs_offset, result.unit),
            threshold_text(result.threshold, result.unit),
            result.worst_pose,
            f"[{style}]{escape(status_label(result.status))}[/{style}]",
        )
    console.print()
    console.print(table)
    for note in report.notes:
        console.print(f"[muted]{STATUS_GLYPHS['info']}[/muted] {escape(note)}")
    if report.failing:
        console.print()
        console.print(
            "[muted]Next:[/muted] recalibrate the arm you trust less (offsets cannot say which), then run "
            "the check again; the commands are in the Markdown report."
        )
    for path in files:
        console.print(f"[muted]Wrote[/muted] {escape(str(path))}")
