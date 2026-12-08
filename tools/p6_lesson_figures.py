# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6's recorded warm-up and the confusion-matrix figure drawn from it, so every figure is a measured result.

The warm-up of chapter 1 grades three scripted "listeners" and the `sort` expert on 40 `val` seeds, with the
training wordings and with the held-out paraphrases. `--record` keeps the part of that run the lesson quotes
(each episode's seed, instruction, named cube, cubes in the box and outcome) in
`projects/p6_language_in_the_loop/reference/warmup.json`; the figure is drawn from that record alone.

    uv run python tools/p6_lesson_figures.py --record \
        projects/p6_language_in_the_loop/outputs/warmup/results.json
    uv run python tools/p6_lesson_figures.py          # rewrite the committed figure
    uv run python tools/p6_lesson_figures.py --check  # exit 1 if it is out of date

Like `tools/lesson_figures.py`, the SVG carries classes, not colours (`s0`, `num`, `zero`…), so the site's
style sheet colours it from the design tokens in both themes. A cell's tint grows with its share of the
row (opacity at most 0.5, so its number keeps at least 7:1 contrast in both themes) and the diagonal, the
cube the instruction named, is outlined: the shape says "named", the number says how many, the tint only
repeats it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Final

ROOT: Final = Path(__file__).resolve().parent.parent
PROJECT: Final = ROOT / "projects" / "p6_language_in_the_loop"
RECORD: Final = PROJECT / "reference" / "warmup.json"
FIGURES: Final = PROJECT / "lesson" / "figures"
OBJECTS: Final = ("red", "green", "blue", "yellow")
COLUMNS: Final = (*OBJECTS, "empty")
PANELS: Final = (("deaf", "nominal"), ("swapped", "nominal"), ("parrot", "nominal"), ("parrot", "held_out"))
SUITE_NAMES: Final = {"nominal": "training wordings", "held_out": "held-out paraphrases"}

WIDTH: Final = 760
LABEL_W: Final = 64.0
CELL_W: Final = 50.0
CELL_H: Final = 34.0
N_W: Final = 46.0
PANEL_W: Final = LABEL_W + CELL_W * len(COLUMNS) + N_W
GAP: Final = WIDTH - 2 * PANEL_W
TITLE_H: Final = 44.0
HEAD_H: Final = 26.0
PANEL_H: Final = TITLE_H + HEAD_H + CELL_H * len(OBJECTS)
ROW_GAP: Final = 36.0
HEIGHT: Final = int(2 * PANEL_H + ROW_GAP + 4)
MAX_TINT: Final = 0.5


@dataclass(frozen=True, slots=True)
class Row:
    """One named cube's episodes in one suite: where they ended."""

    named: str
    episodes: int
    cells: tuple[int, ...]
    """Episodes per column of `COLUMNS`: each cube in the box, then the box empty."""


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def record(results: Path) -> dict[str, Any]:
    """The compact record of a warm-up `results.json`: what the lesson and the figure use."""
    data = _load(results)
    policies: dict[str, Any] = {}
    for policy in data["policies"]:
        suites = {}
        for suite in policy["suites"]:
            episodes = [
                {
                    "seed": e["seed"],
                    "instruction": e["instruction"],
                    "named": e["named_object"],
                    "in_box": e["metrics"]["objects_in_box"],
                    "success": e["success"],
                }
                for e in suite["episodes"]
            ]
            suites[suite["suite_id"]] = {
                "split": suite["split"],
                "instructions": suite["instructions"] or "train",
                "n": suite["n"],
                "successes": suite["successes"],
                "wrong_object": sum(bool(e["metrics"]["wrong_object"]) for e in suite["episodes"]),
                "episodes": episodes,
            }
        policies[policy["id"]] = suites
    return {
        "description": (
            "P6 chapter 1 warm-up, recorded by tools/p6_lesson_figures.py --record from: cd "
            "projects/p6_language_in_the_loop && PYTHONPATH=. uv run benchtop grade warmup.yaml "
            "-p deaf=listeners:Deaf -p swapped=listeners:Swapped -p parrot=listeners:Parrot -p expert=expert "
            "--no-videos --out outputs/warmup"
        ),
        "benchtop_version": data["benchtop_version"],
        "sim_version": data["sim_version"],
        "seed_list_sha256": data["seed_list_sha256"],
        "policies": policies,
    }


def rows(suite: dict[str, Any]) -> tuple[Row, ...]:
    """The suite's confusion matrix, one row per named cube in scene order."""
    out = []
    for named in OBJECTS:
        mine = [e for e in suite["episodes"] if e["named"] == named]
        cells = tuple(sum(cube in e["in_box"] for e in mine) for cube in OBJECTS)
        out.append(Row(named, len(mine), (*cells, sum(not e["in_box"] for e in mine))))
    return tuple(out)


def _text(x: float, y: float, text: str, cls: str, anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{escape(text)}</text>'


def _panel(x0: float, y0: float, policy: str, suite_id: str, suite: dict[str, Any]) -> list[str]:
    parts = [
        _text(x0, y0 + 16, f"{policy} · {SUITE_NAMES[suite_id]}", "label"),
        _text(x0, y0 + 35, f"{suite['successes']}/{suite['n']} succeeded", "sublabel muted"),
    ]
    top = y0 + TITLE_H
    parts.append(_text(x0, top + 17, "named", "sublabel muted"))
    for j, column in enumerate(COLUMNS):
        parts.append(_text(x0 + LABEL_W + (j + 0.5) * CELL_W, top + 17, column, "sublabel muted", "middle"))
    parts.append(_text(x0 + PANEL_W - 4, top + 17, "total", "sublabel muted", "end"))
    for i, row in enumerate(rows(suite)):
        y = top + HEAD_H + i * CELL_H
        parts.append(_text(x0, y + CELL_H / 2 + 5, row.named, "label"))
        for j, count in enumerate(row.cells):
            x = x0 + LABEL_W + j * CELL_W
            box = f'x="{x + 2:.1f}" y="{y + 2:.1f}" width="{CELL_W - 4:.1f}" height="{CELL_H - 4:.1f}"'
            if count:
                tint = MAX_TINT * count / row.episodes
                parts.append(f'<rect class="s0" fill-opacity="{tint:.2f}" {box}/>')
            if j < len(OBJECTS) and OBJECTS[j] == row.named:
                parts.append(f'<rect class="zero" fill="none" {box}/>')
            cls = "num" if count else "tick"
            parts.append(_text(x + CELL_W / 2, y + CELL_H / 2 + 5, str(count), cls, "middle"))
        parts.append(_text(x0 + PANEL_W - 4, y + CELL_H / 2 + 5, str(row.episodes), "tick", "end"))
    return parts


def _describe(policy: str, suite_id: str, suite: dict[str, Any]) -> str:
    cells = []
    for row in rows(suite):
        ended = [f"{n} {c}" for c, n in zip(COLUMNS, row.cells, strict=True) if n]
        cells.append(
            f"{row.named} named {row.episodes} times, box ended with {', '.join(ended) or 'nothing'}"
        )
    return f"{policy}, {SUITE_NAMES[suite_id]}, {suite['successes']} of {suite['n']} succeeded: " + "; ".join(
        cells
    )


def confusion_figure(data: dict[str, Any]) -> str:
    """Chapter 1: the confusion matrices of three listeners, and of the parrot on the paraphrases."""
    parts: list[str] = []
    descriptions = []
    for k, (policy, suite_id) in enumerate(PANELS):
        suite = data["policies"][policy][suite_id]
        x0 = (k % 2) * (PANEL_W + GAP)
        y0 = (k // 2) * (PANEL_H + ROW_GAP)
        parts += _panel(x0, y0, policy, suite_id, suite)
        descriptions.append(_describe(policy, suite_id, suite))
    title = "Which cube ended in the box, for each cube the instruction named"
    desc = (
        "Four confusion matrices of the warm-up on 40 validation seeds; rows are the named cube, columns the "
        "cube in the box at the end or an empty box, the named cube's cell outlined. "
        + ". ".join(descriptions)
    )
    return (
        f'<svg class="chart" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        'aria-labelledby="p6-confusion-t p6-confusion-d" preserveAspectRatio="xMinYMin meet">'
        f'<title id="p6-confusion-t">{escape(title)}</title><desc id="p6-confusion-d">{escape(desc)}.</desc>'
        + "".join(parts)
        + "</svg>"
    )


def figures() -> dict[Path, str]:
    """Every P6 lesson figure: its path and its SVG markup, ending in a newline."""
    data = _load(RECORD)
    return {FIGURES / "warmup-confusion.svg": confusion_figure(data) + "\n"}


def stale() -> list[Path]:
    """The committed figures that are missing or differ from what the record produces."""
    return [
        path
        for path, svg in figures().items()
        if not path.exists() or path.read_text(encoding="utf-8") != svg
    ]


def main(argv: list[str] | None = None) -> int:
    """Record the warm-up, write the figures, or with `--check` report the stale ones."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="Exit 1 if a committed figure is out of date.")
    parser.add_argument(
        "--record", type=Path, help="A warm-up results.json to keep in reference/warmup.json."
    )
    args = parser.parse_args(argv)
    if args.check:
        old = stale()
        for path in old:
            print(f"{path.relative_to(ROOT)} is out of date. Run `uv run python tools/p6_lesson_figures.py`.")
        return 1 if old else 0
    if args.record is not None:
        RECORD.write_text(json.dumps(record(args.record), indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {RECORD.relative_to(ROOT)}")
    for path, svg in figures().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
