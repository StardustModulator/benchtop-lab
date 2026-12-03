# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What `benchtop teleop` shows: the header, the live status panel, the key table and the summary.

Rendering only: semantic styles from `benchtop_lab.console` (so `NO_COLOR` and light or dark terminals work),
status as a word plus a glyph (never colour alone), numbers with a true minus sign and their units.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from rich.console import Group
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from benchtop_lab.console import STATUS_GLYPHS

if TYPE_CHECKING:
    from pathlib import Path

    from rich.console import Console, RenderableType

    from benchtop_lab.teleop.record import TeleopResult, TeleopSettings, TeleopView

__all__ = ["header_rows", "key_table", "live_panel", "print_rows", "summary_rows"]

_REASONS: Final = {
    "success": "succeeded",
    "time_limit": "ran out of time",
    "operator": "ended early",
    "discarded": "discarded",
}


def unicode_ok(console: Console) -> bool:
    """Whether the console can print `✓`, `−` and `×` (otherwise ASCII fallbacks)."""
    return console.encoding.lower().startswith("utf")


def glyph(console: Console, status: str, fallback: str) -> str:
    """A status glyph, or its ASCII fallback on a non-UTF-8 stream."""
    return STATUS_GLYPHS[status] if unicode_ok(console) else fallback


def number(value: float, digits: int, console: Console) -> str:
    """`value` with `digits` decimals and a true minus sign (`−0.004`); `-0` prints as `0`."""
    text = f"{value:.{digits}f}"
    if text.lstrip("-").strip("0.") == "":
        text = text.lstrip("-")
    return text.replace("-", "−") if unicode_ok(console) else text


def print_rows(console: Console, rows: list[tuple[str, str]]) -> None:
    """Spec rows: a muted label column, then the value (long commands stay on one copy-pasteable line)."""
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        console.print(f"  [muted]{label:<{width}}[/muted]  {value}", soft_wrap=True, highlight=False)


def header_rows(settings: TeleopSettings, root: Path, inputs: str, console: Console) -> list[tuple[str, str]]:
    """The spec rows printed once before the session starts."""
    height, width = settings.image_size
    times = "×" if unicode_ok(console) else "x"
    storage = "MP4 video" if settings.video else "PNG images"
    cameras = (
        f"{', '.join(settings.cameras)} · {height}{times}{width} px · {storage}"
        if settings.cameras
        else "none (state-only dataset)"
    )
    kept = "successful episodes only" if settings.success_only else "every episode you do not discard"
    return [
        ("Dataset", f"{escape(str(root))} [muted]({escape(settings.repo_id)})[/muted]"),
        ("Episodes", f"{settings.episodes:,} · {kept} · {settings.episode_seconds:g} s limit each"),
        ("Seeds", f"train, from {settings.first_seed:,} · region {escape(settings.region)}"),
        ("Cameras", escape(cameras)),
        ("Input", escape(inputs)),
    ]


def key_table(console: Console) -> Table:
    """The key help as a two-column grid (keys in bold, what they do muted)."""
    from benchtop_sim.teleop import KEY_HELP  # noqa: PLC0415

    table = Table.grid(padding=(0, 2))
    table.add_column(no_wrap=True)
    table.add_column()
    for keys, meaning in KEY_HELP:
        label = keys if unicode_ok(console) else keys.replace("↑", "up").replace("↓", "down")
        label = label.replace("←", "left").replace("→", "right") if not unicode_ok(console) else label
        table.add_row(Text(label, style="accent"), Text(meaning, style="muted"))
    return table


def live_panel(view: TeleopView, settings: TeleopSettings, console: Console) -> RenderableType:
    """The block redrawn after every step: phase, episode, gripper pose, step size, last message, keys."""
    episode = min(view.saved + 1, settings.episodes)
    bullet = glyph(console, "info", "*")
    if view.phase == "recording":
        elapsed = f"{view.step / 30:.1f} s of {view.limit / 30:g} s"
        phase = (
            f"[error]{bullet} RECORDING[/error]  episode {episode} of {settings.episodes} · seed {view.seed}"
        )
        phase += f" · {elapsed}" + (f" · stage {escape(view.stage)}" if view.stage else "")
    else:
        phase = (
            f"[accent]{bullet} READY[/accent]  episode {episode} of {settings.episodes} · seed {view.seed}"
        )
        phase += " · press Enter to start"
    status = view.status
    x, y, z = status.command.position
    pose = (
        f"x {number(x, 3, console)}  y {number(y, 3, console)}  z {number(z, 3, console)} m"
        f" · pitch {number(math.degrees(status.command.pitch), 0, console)}°"
        f" · roll {number(math.degrees(status.command.roll), 0, console)}°"
        f" · open {status.gripper:.0f} %"
    )
    steps = status.steps
    step = (
        f"{steps.position_m * 1000:g} mm · {math.degrees(steps.angle_rad):g}° · {steps.gripper:g} % per press"
    )
    lines: list[RenderableType] = [
        Text.from_markup(phase),
        Text.from_markup(f"  [muted]Gripper[/muted]  {pose}"),
        Text.from_markup(f"  [muted]Step   [/muted]  {step}"),
    ]
    if status.at_limit:
        warn = glyph(console, "warning", "!")
        lines.append(
            Text.from_markup(
                f"  [warning]{warn} At a limit:[/warning] the arm cannot follow that input; "
                "it stopped where it could."
            )
        )
    if view.message:
        lines.append(Text(f"  {view.message}", style="muted"))
    lines.extend([Text(""), key_table(console)])
    return Group(*lines)


def reason_text(reason: str) -> str:
    """How an episode ended, in words (`ran out of time`, `ended early`, ...)."""
    return _REASONS.get(reason, reason.replace("_", " "))


def summary_rows(result: TeleopResult, train: str | None) -> list[tuple[str, str]]:
    """The spec rows of the closing summary."""
    left_out = (
        " · ".join(
            f"{count:,} {_REASONS.get(reason, reason)}" for reason, count in sorted(result.dropped.items())
        )
        or "none"
    )
    rows = [
        ("Seeds used", f"{result.tried:,}"),
        ("Successful", f"{result.successes:,} of the saved episodes"),
        ("Left out", left_out),
    ]
    if train is not None:
        rows.append(("Train", escape(train)))
    return rows
