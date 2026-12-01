# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Task cards for the docs site: one Markdown page body per task, and the table of every task.

The docs site renders these at build time (`tools/docs_hooks.py` replaces the marker comments
`<!-- benchtop:task-card NAME -->` and `<!-- benchtop:task-index -->`), so a task's page always matches its
code: the description is the task module's docstring, and the observations, actions, metrics and workspace
regions are read from a real environment by `benchtop_sim.describe.describe_task`.

Numbers follow the site's typography: a true minus sign, en dashes in ranges and a non-breaking space
between a number and its unit.

Examples:
    >>> from benchtop_sim.describe import describe_task
    >>> card = task_card_markdown(describe_task("reach"))
    >>> card.splitlines()[0].startswith("Move the gripper tip")
    True
    >>> "## Metrics" in card
    True
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_sim.describe import RegionEntry, TaskInfo

__all__ = ["INDEX_MARKER", "card_marker", "task_card_markdown", "task_index_markdown"]

INDEX_MARKER: Final[str] = "<!-- benchtop:task-index -->"
"""The comment the docs hook replaces with `task_index_markdown` of every registered task."""

_NBSP: Final[str] = "\u00a0"
_MINUS: Final[str] = "\u2212"
_EN_DASH: Final[str] = "\u2013"
_ARROW: Final[str] = " → "
_REGION_TITLE: Final = {"in_distribution": "In distribution", "extrapolation": "Extrapolation ring"}


def card_marker(name: str) -> str:
    """The comment the docs hook replaces with the card of task `name`."""
    return f"<!-- benchtop:task-card {name} -->"


def _num(value: float, digits: int = 2) -> str:
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{value:.0f}"
    return text.replace("-", _MINUS) if text not in {"-0", "-0.0"} else "0"


def _span(low: float, high: float, unit: str, digits: int = 2) -> str:
    """A range with its unit once: `0.17–0.26 m`, or `−35° to 35°` when a sign would collide with the dash."""
    gap = "" if unit == "°" else _NBSP
    if low == high:
        return f"{_num(low, digits)}{gap}{unit}"
    if low < 0 or high < 0:
        return f"{_num(low, digits)}{gap}{unit} to {_num(high, digits)}{gap}{unit}"
    return f"{_num(low, digits)}{_EN_DASH}{_num(high, digits)}{gap}{unit}"


def _shape(shape: Sequence[int]) -> str:
    return " × ".join(str(n) for n in shape) if shape else "scalar"


def _region_row(region: RegionEntry) -> str:
    height = _span(region.height_m[0], region.height_m[1], "m", 3)
    return (
        f"| {_REGION_TITLE.get(region.name, region.name)} (`{region.name}`) "
        f"| {_span(*region.radius_m, 'm', 3)} | {_span(*region.yaw_deg, '°', 0)} | {height} "
        f"| {region.description} |"
    )


def _without_metrics(details: str) -> str:
    """The task description without its **Metrics** paragraph, which the Metrics table replaces."""
    paragraphs = [p for p in details.split("\n\n") if not p.lstrip().startswith("**Metrics**")]
    return "\n\n".join(paragraphs)


def task_card_markdown(info: TaskInfo) -> str:
    """The body of a task's docs page, from its lead paragraph down (the page supplies the title).

    Args:
        info: The task's description from `benchtop_sim.describe.describe_task`.

    Returns:
        Markdown using the site's extensions (attribute lists for the lead paragraph, tables, admonitions).
    """
    seconds = info.episode_seconds
    objects = ", ".join(f"`{obj.name}` ({obj.role})" for obj in info.objects) or "none"
    glance = [
        "| Property | Value |",
        "| --- | --- |",
        f"| Example instruction | “{info.instruction}” |",
        f"| Stages | {_ARROW.join(f'`{stage}`' for stage in info.stages)} |",
        f"| Episode limit | {info.episode_length}{_NBSP}steps "
        f"({_num(seconds)}{_NBSP}s at {info.fps}{_NBSP}fps); "
        "the episode ends on the first successful step |",
        f"| Objects | {objects} |",
        f"| Cameras | {', '.join(f'`{camera}`' for camera in info.cameras)} |",
    ]
    observation = [
        "| Key | LeRobot feature | Shape | Type | Content |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| `{entry.key}` | `{entry.lerobot_key}` | {_shape(entry.shape)} | `{entry.dtype}` | "
            f"{entry.description}{' (optional)' if entry.optional else ''} |"
            for entry in info.observation
        ),
    ]
    action = [
        "| # | Name | Range | Unit |",
        "| ---: | --- | ---: | --- |",
        *(
            f"| {index} | `{entry.name}` | {_num(entry.low, 1)} to {_num(entry.high, 1)} | {entry.unit} |"
            for index, entry in enumerate(info.action)
        ),
    ]
    metrics = [
        "| Metric | From | Meaning |",
        "| --- | --- | --- |",
        *(
            f"| `{entry.name}` | {'task' if entry.source == 'task' else 'environment'} | "
            f"{entry.description or 'Not documented yet.'} |"
            for entry in info.metrics
        ),
    ]
    sections = [
        f"{info.summary}\n{{ .lead }}",
        "## At a glance\n\n" + "\n".join(glance),
        f"## The task\n\n{_without_metrics(info.details)}" if info.details else "",
        "## Observations\n\nWhat a policy receives every step. Images are RGB, 128 × 128 by default "
        "(`EnvConfig(image_size=...)`).\n\n" + "\n".join(observation),
        "## Actions\n\nSix absolute joint targets in LeRobot's SO-101 units, in this order; the measured "
        "joint positions (`agent_pos`) use the same names and units. Targets beyond a limit are clipped.\n\n"
        + "\n".join(action),
        '## Metrics\n\nReported in `info["metrics"]` after every step; the last step\'s values describe the '
        "episode.\n\n" + "\n".join(metrics),
    ]
    if info.regions:
        regions = [
            "| Region | Distance from the base | Direction | Height | Purpose |",
            "| --- | --- | --- | --- | --- |",
            *(_region_row(region) for region in info.regions),
        ]
        sections.append(
            "## Workspace regions\n\nWhere episodes start (the description above says what each region "
            "places), measured from the arm's base: distance in the "
            "table plane, direction counter-clockwise from straight ahead, height above the table. The "
            "extrapolation ring is the outer sector with the in-distribution one cut out.\n\n"
            + "\n".join(regions)
        )
    sections.append(
        "## Try it\n\n"
        f"```bash\nuv run benchtop envs show {info.name}   # this card in the terminal\n"
        f"uv run benchtop envs view {info.name}   # watch the arm in the scene\n```\n\n"
        "```python\nfrom benchtop_sim import BenchtopEnv, EnvConfig, make_task\n\n"
        f'env = BenchtopEnv(make_task("{info.name}"), EnvConfig(cameras=()))  # state only: fastest\n'
        "obs, info = env.reset(seed=0)\n"
        'obs, reward, terminated, truncated, info = env.step(obs["agent_pos"])  # hold still\n'
        'print(info["stage"], info["metrics"])\n```'
    )
    return "\n\n".join(section for section in sections if section) + "\n"


def task_index_markdown(infos: Sequence[TaskInfo]) -> str:
    """A table of tasks: name (linking to its card), what it asks, stages and episode limit.

    Args:
        infos: The tasks to list, in display order. Each card is expected at `<name>.md` beside the index.
    """
    rows = [
        "| Task | What it asks | Stages | Limit |",
        "| --- | --- | --- | ---: |",
        *(
            f"| [`{info.name}`]({info.name}.md) | {info.summary} | "
            f"{_ARROW.join(f'`{stage}`' for stage in info.stages)} | {info.episode_length}{_NBSP}steps |"
            for info in infos
        ),
    ]
    return "\n".join(rows) + "\n"
