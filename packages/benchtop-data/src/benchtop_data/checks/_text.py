# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Small helpers for writing finding text consistently."""

from collections.abc import Sequence
from typing import Final

__all__ = ["episode_list", "number", "plural"]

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
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    if text in {"-0", ""}:
        text = "0"
    return text.replace("-", "\N{MINUS SIGN}")
