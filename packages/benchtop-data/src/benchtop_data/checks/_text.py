# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Small helpers for writing finding text consistently."""

import shlex
from collections.abc import Sequence
from pathlib import PurePath
from typing import Final

__all__ = [
    "delete_command",
    "episode_list",
    "number",
    "plural",
    "quantile_stats_command",
    "recompute_stats_command",
    "verb",
]

_LISTED: Final = 8


def plural(count: int, noun: str, many: str | None = None) -> str:
    """`plural(1, "episode")` → `1 episode`; `plural(3, "episode")` → `3 episodes`."""
    return f"{count} {noun if count == 1 else (many or noun + 's')}"


def episode_list(episodes: Sequence[int], *, limit: int = _LISTED) -> str:
    """Name affected episodes compactly: `episodes 3, 7 and 9`, or `episodes 0, 1, 2, … (12 in total)`."""
    items = sorted(episodes)
    if not items:
        return "no episodes"
    noun = "episode" if len(items) == 1 else "episodes"
    if len(items) > limit:
        return f"{noun} {', '.join(map(str, items[:limit]))}, … ({len(items)} in total)"
    if len(items) == 1:
        return f"{noun} {items[0]}"
    return f"{noun} {', '.join(map(str, items[:-1]))} and {items[-1]}"


def number(value: float, digits: int = 2) -> str:
    """Format a measurement without trailing zeros: `30.0` → `30`, `0.125` → `0.12` (true minus sign)."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in {"-0", ""}:
        text = "0"
    return text.replace("-", "\N{MINUS SIGN}")


def verb(count: int, one: str, many: str) -> str:
    """`verb(1, "lasts", "last")` → `lasts`: agree a verb with a count."""
    return one if count == 1 else many


def delete_command(repo_id: str | None, path: str | None, episodes: Sequence[int]) -> str:
    """The LeRobot 0.7 command that deletes episodes from a dataset (in place, keeping a backup).

    Args:
        repo_id: Hub id of the dataset, or `None` for a local folder.
        path: Local folder, or `None` for a Hub dataset.
        episodes: Episode indices to delete.
    """
    if repo_id:
        source = f"--repo_id {shlex.quote(repo_id)}"
    else:
        name = PurePath(path or "dataset").name or "dataset"
        source = f"--repo_id {shlex.quote('local/' + name)} --root {shlex.quote(path or '.')}"
    indices = ", ".join(map(str, sorted(episodes)))
    return (
        f"lerobot-edit-dataset {source} --operation.type delete_episodes "
        f'--operation.episode_indices "[{indices}]"'
    )


def _source(repo_id: str | None, path: str | None, *, flag: str = "--repo_id", root: str = "--root") -> str:
    if repo_id:
        return f"{flag} {shlex.quote(repo_id)}"
    name = PurePath(path or "dataset").name or "dataset"
    return f"{flag} {shlex.quote('local/' + name)} {root} {shlex.quote(path or '.')}"


def recompute_stats_command(repo_id: str | None, path: str | None) -> str:
    """The LeRobot 0.7 command that recomputes `meta/stats.json` from the data, in place."""
    source = _source(repo_id, path)
    target = source.split()[1]
    return (
        f"lerobot-edit-dataset {source} --new_repo_id {target} --operation.type recompute_stats "
        "--operation.overwrite true"
    )


def quantile_stats_command(repo_id: str | None, path: str | None) -> str:
    """The LeRobot 0.7 command that adds quantiles (q01 … q99) to `meta/stats.json`."""
    source = _source(repo_id, path, flag="--repo-id", root="--root")
    return f"python -m lerobot.scripts.augment_dataset_quantile_stats {source}"
