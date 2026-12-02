# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Terminal and JSON output of `benchtop envs list` and `benchtop envs show`.

Tables use the shared semantic theme, right-aligned tabular numbers and real minus signs; a stream that
cannot encode Unicode gets ASCII. Terminals narrower than `NARROW_COLUMNS` get stacked blocks or fewer columns
instead of wide tables, so nothing is cut off at 40 columns. The JSON forms carry the same facts for scripts.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from rich import box
from rich.markdown import Markdown
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from benchtop_lab.console import STATUS_GLYPHS
from benchtop_lab.doctor.report import is_unicode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from benchtop_sim.describe import ObservationEntry, TaskInfo
    from benchtop_sim.envhub import ExportResult

__all__ = [
    "NARROW_COLUMNS",
    "TaskRow",
    "info_as_json",
    "print_exports",
    "print_task_info",
    "print_task_list",
    "rows_as_json",
    "task_rows",
]

NARROW_COLUMNS: Final = 72
"""Below this width tables drop their prose columns and headings drop their notes."""
WIDE_COLUMNS: Final = 112
"""From this width the observation table has room for LeRobot's feature names as a column."""

_ASCII: Final = str.maketrans(
    {
        "\N{MINUS SIGN}": "-",
        "\N{EN DASH}": "-",
        "\N{EM DASH}": "-",
        "\N{SUPERSCRIPT THREE}": "^3",
        "\N{MIDDLE DOT}": "|",
        "\N{RIGHTWARDS ARROW}": "->",
        "\N{MULTIPLICATION SIGN}": "x",
        "\N{LEFT DOUBLE QUOTATION MARK}": '"',
        "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
        "\N{DEGREE SIGN}": " deg",
        "\N{PLUS-MINUS SIGN}": "+/-",
    }
)
_ASCII_HEAD: Final = box.Box("    \n    \n -- \n    \n    \n    \n    \n    \n", ascii=True)


@dataclass(frozen=True, slots=True)
class TaskRow:
    """One line of `benchtop envs list`.

    Attributes:
        name: Task name.
        summary: One sentence.
        stages: Ordered stage names.
        episode_length: Default step limit.
        fps: Control rate.
    """

    name: str
    summary: str
    stages: tuple[str, ...]
    episode_length: int
    fps: int


def task_rows() -> list[TaskRow]:
    """Every registered task, sorted by name, without building any environment (fast)."""
    from benchtop_sim import LEROBOT_SIM, TASKS, make_task  # noqa: PLC0415 (lazy: keeps --help fast)
    from benchtop_sim.describe import task_summary  # noqa: PLC0415

    fps = int(str(LEROBOT_SIM["fps"]))
    rows = []
    for name in sorted(TASKS):
        task = make_task(name)
        rows.append(TaskRow(name, task_summary(task)[0], task.stages, task.episode_length, fps))
    return rows


def rows_as_json(rows: Sequence[TaskRow]) -> list[dict[str, Any]]:
    """The list as JSON-ready dicts (with `episode_seconds`)."""
    return [{**dataclasses.asdict(row), "episode_seconds": row.episode_length / row.fps} for row in rows]


def info_as_json(info: TaskInfo) -> dict[str, Any]:
    """A task description as a JSON-ready dict, with LeRobot's feature names and the episode in seconds."""
    data = dataclasses.asdict(info)
    data["episode_seconds"] = info.episode_seconds
    for entry, item in zip(info.observation, data["observation"], strict=True):
        item["lerobot_key"] = entry.lerobot_key
    return data


class _Look:
    """Unicode where the stream can encode it, ASCII otherwise."""

    def __init__(self, console: Console) -> None:
        self.unicode = is_unicode(console)
        self.head = box.SIMPLE_HEAD if self.unicode else _ASCII_HEAD

    def __call__(self, text: str) -> str:
        return text if self.unicode else text.translate(_ASCII).encode("ascii", "replace").decode()

    def number(self, value: float, digits: int = 1) -> str:
        return self(f"{value:.{digits}f}".replace("-", "\N{MINUS SIGN}"))

    def span(self, low: float, high: float, digits: int, unit: str = "") -> str:
        joiner = " to " if low < 0 else "\N{EN DASH}"
        return self(f"{self.number(low, digits)}{joiner}{self.number(high, digits)}{unit}")

    def table(self, *columns: tuple[str, bool]) -> Table:
        table = Table(box=self.head, pad_edge=False, header_style="accent", show_edge=False)
        for title, numeric in columns:
            table.add_column(title, justify="right" if numeric else "left", overflow="fold")
        return table


def _seconds(steps: int, fps: int) -> str:
    return f"{steps} steps \N{MIDDLE DOT} {steps / fps:g} s"


def print_task_list(rows: Sequence[TaskRow], console: Console) -> None:
    """Print `benchtop envs list`.

    Args:
        rows: From `task_rows`.
        console: Where to print (`benchtop_lab.console.make_console`).
    """
    look = _Look(console)
    console.print()
    console.print(f"[accent]Benchtop Lab tasks[/accent] [muted]({len(rows)})[/muted]")
    if console.width < NARROW_COLUMNS:
        for row in rows:
            console.print(Text(row.name, style="accent"))
            console.print(Padding(Text(look(row.summary)), (0, 0, 0, 2)))
            stages = look(" \N{RIGHTWARDS ARROW} ".join(row.stages))
            console.print(
                Padding(Text(f"{stages}; {look(_seconds(row.episode_length, row.fps))}"), (0, 0, 0, 2))
            )
    else:
        table = look.table(("Task", False), ("Stages", False), ("Limit", True), ("What it asks", False))
        for row in rows:
            table.add_row(
                Text(row.name, style="accent"),
                look(" \N{RIGHTWARDS ARROW} ".join(row.stages)),
                look(_seconds(row.episode_length, row.fps)),
                Text(look(row.summary)),
            )
        console.print(table)
    console.print()
    first = rows[0].name if rows else "reach"
    console.print(f"[muted]Details:[/muted] benchtop envs show {first}", soft_wrap=True)
    console.print(f"[muted]Watch:[/muted]   benchtop envs view {first}", soft_wrap=True)


def print_exports(results: Sequence[ExportResult], hub_root: str, console: Console) -> None:
    """Print `benchtop envs export --all`: one row per exported task, then how to check and use them.

    Args:
        results: From `benchtop_sim.envhub.export_all`.
        hub_root: The exports' parent folder as LeRobot should be given it (starting with `./` when relative).
        console: Where to print (`benchtop_lab.console.make_console`).
    """
    look = _Look(console)
    glyph = STATUS_GLYPHS["success"] if look.unicode else "+"
    total = sum(result.total_bytes for result in results) / 1e6
    console.print()
    console.print(
        f"[success]{glyph}[/success] Exported [accent]{len(results)} tasks[/accent] to {escape(hub_root)}  "
        f"[muted]{look.number(total)} MB[/muted]",
        soft_wrap=True,
    )
    # The heading names the parent folder; narrow terminals drop the per-task path rather than wrap it.
    wide = console.width >= NARROW_COLUMNS
    columns = [("Task", False), ("Files", True), ("Size (MB)", True)]
    table = look.table(*columns, *([("Folder", False)] if wide else []))
    for result in results:
        cells: list[str | Text] = [
            Text(result.task, style="accent"),
            str(len(result.files)),
            look.number(result.total_bytes / 1e6),
        ]
        if wide:
            cells.append(Text(f"{hub_root}/{result.task}"))
        table.add_row(*cells)
    console.print(table)
    console.print()
    first = results[0].task if results else "reach"
    folder = f"{escape(hub_root)}/{first}"
    console.print(f"[muted]Check one:[/muted] benchtop envs verify {folder}", soft_wrap=True)
    console.print(
        f"[muted]Use one:[/muted]   lerobot-eval --env.type=envhub --env.hub_path={folder} "
        "--env.trust_remote_code=true --policy.path=<checkpoint>",
        soft_wrap=True,
    )


def print_task_info(info: TaskInfo, console: Console) -> None:
    """Print `benchtop envs show`: overview, the task's own description, spaces, metrics and regions.

    Args:
        info: From `benchtop_sim.describe.describe_task`.
        console: Where to print.
    """
    look = _Look(console)
    narrow = console.width < NARROW_COLUMNS
    console.print()
    console.print(Text.assemble((info.name, "accent"), (look(f" \N{MIDDLE DOT} {info.summary}"), "")))
    console.print()
    _overview(info, console, look)
    if info.details:
        _heading(console, "About")
        console.print(Padding(Markdown(look(info.details)), (0, 0, 0, 2)))
    _observation(info, console, look, narrow=narrow)
    _heading(console, "Action", "absolute joint targets; observation.state uses the same units")
    if narrow:  # the joint names stay whole; the range and unit share one folding column
        table = look.table(("Name", False), ("Range", False))
        for action in info.action:
            table.add_row(action.name, look.span(action.low, action.high, 1, f" {action.unit}"))
    else:
        table = look.table(("#", True), ("Name", False), ("Min", True), ("Max", True), ("Unit", False))
        for index, action in enumerate(info.action):
            low, high = look.number(action.low), look.number(action.high)
            table.add_row(str(index), action.name, low, high, action.unit)
    table.columns[1 - narrow].min_width = max(len(action.name) for action in info.action)
    console.print(Padding(table, (0, 0, 0, 2)))
    _heading(console, "Metrics", 'info["metrics"] after every step; the final step describes the episode')
    table = look.table(("Metric", False), ("Meaning", False))
    table.columns[0].min_width = max((len(metric.name) for metric in info.metrics), default=0)
    for metric in info.metrics:
        table.add_row(metric.name, Text(look(metric.description or "(undocumented)")))
    console.print(Padding(table, (0, 0, 0, 2)))
    if info.regions:
        _heading(console, "Regions", "where episodes start: EnvConfig(region=...)")
        if narrow:  # one block per region: the name, then each range on its own line
            for index, region in enumerate(info.regions):
                block = Text(region.name, style="accent")
                for label, bounds, digits, unit in (
                    ("radius", region.radius_m, 2, " m"),
                    ("yaw", region.yaw_deg, 0, "\N{DEGREE SIGN}"),
                    ("height", region.height_m, 2, " m"),
                ):
                    block.append(f"\n{label:<7} ", style="muted")
                    block.append(look.span(*bounds, digits, unit))
                console.print(Padding(block, (int(index > 0), 0, 0, 2)))
        else:
            table = look.table(("Region", False), ("Radius (m)", True), (look("Yaw (\N{DEGREE SIGN})"), True))
            table.add_column(look("Height (m)"), justify="right")
            table.add_column("Use", overflow="fold")
            table.columns[0].min_width = max(len(region.name) for region in info.regions)
            for region in info.regions:
                cells = [
                    region.name,
                    look.span(*region.radius_m, 2),
                    look.span(*region.yaw_deg, 0),
                    look.span(*region.height_m, 2),
                ]
                table.add_row(*cells, Text(look(region.description)))
            console.print(Padding(table, (0, 0, 0, 2)))
    console.print()
    console.print(f"[muted]Watch it:[/muted]  benchtop envs view {info.name}", soft_wrap=True)
    console.print(
        f"[muted]Export it:[/muted] benchtop envs export {info.name} --out envhub/{info.name}", soft_wrap=True
    )


def _observation(info: TaskInfo, console: Console, look: _Look, *, narrow: bool) -> None:
    """The observation space: a table (LeRobot's names as a column or listed below it), or stacked blocks."""
    wide = console.width >= WIDE_COLUMNS
    note = "what the policy sees" + ("; LeRobot's feature names on the right" if wide else "")
    _heading(console, "Observation", note)

    def shape(entry: ObservationEntry) -> str:
        return look(" \N{MULTIPLICATION SIGN} ".join(map(str, entry.shape)))

    def content(entry: ObservationEntry) -> Text:  # task prose: never parsed as Rich markup
        note = " (optional: environment_state=True)" if entry.optional else ""
        return Text(look(entry.description + note))

    if narrow:  # one block per key: name and type on a line, then the prose, then LeRobot's name
        for index, entry in enumerate(info.observation):
            if index:
                console.print()
            block = Text.assemble((entry.key, "accent"), "  ", (f"{shape(entry)} {entry.dtype}", "muted"))
            block.append(f"\n{content(entry)}\n")
            block.append(look(f"LeRobot: {entry.lerobot_key}"), style="muted")
            console.print(Padding(block, (0, 0, 0, 2)))
        return
    table = look.table(("Key", False), ("Shape", True), ("Type", False), ("Content", False))
    # Identifiers never wrap mid-name; the prose column takes the squeeze.
    table.columns[0].min_width = max(len(entry.key) for entry in info.observation)
    if wide:
        table.add_column("LeRobot feature", no_wrap=True)
    for entry in info.observation:
        cells: list[str | Text] = [entry.key, shape(entry), entry.dtype, content(entry)]
        table.add_row(*cells, *([entry.lerobot_key] if wide else []))
    console.print(Padding(table, (0, 0, 0, 2)))
    if not wide:
        names = Table(box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0))
        names.add_column(no_wrap=True)
        names.add_column(style="muted", no_wrap=True)
        names.add_column(overflow="fold")
        for entry in info.observation:
            names.add_row(entry.key, look("\N{RIGHTWARDS ARROW}"), entry.lerobot_key)
        console.print(Padding(Text("LeRobot feature names", style="muted"), (1, 0, 0, 2)))
        console.print(Padding(names, (0, 0, 0, 2)))


def _heading(console: Console, title: str, note: str = "") -> None:
    console.print()
    line = Text(title, style="accent")
    if note and console.width >= NARROW_COLUMNS:
        line.append(f"  {note}", style="muted")
    console.print(line)


def _overview(info: TaskInfo, console: Console, look: _Look) -> None:
    objects = (
        ", ".join(f"{obj.name} ({obj.shape}, {obj.role})" for obj in info.objects)
        or "none besides the arm and table"
    )
    rows = (
        (
            "Instruction",
            f"\N{LEFT DOUBLE QUOTATION MARK}{info.instruction}\N{RIGHT DOUBLE QUOTATION MARK} (example)",
        ),
        ("Stages", " \N{RIGHTWARDS ARROW} ".join(info.stages) + " (success reaches the last)"),
        (
            "Episode",
            f"{_seconds(info.episode_length, info.fps)} at {info.fps} fps; ends on the first success",
        ),
        ("Cameras", ", ".join(info.cameras)),
        ("Objects", objects),
    )
    table = Table(box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0))
    table.add_column(style="muted", no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in rows:
        table.add_row(label, Text(look(value)))
    console.print(Padding(table, (0, 0, 0, 2)))
