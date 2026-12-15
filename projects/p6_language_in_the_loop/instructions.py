# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6 chapter 2: the words a `sort` policy is trained on, the words it is tested on, and what a dataset holds.

Run from the project folder:

    uv run python instructions.py                    # the two sets of wordings and their new words
    uv run python instructions.py outputs/recorded   # ... and which instructions a dataset demonstrates

Nothing is downloaded. A dataset is read from its LeRobot v3 metadata (`meta/episodes/`), where every episode
lists the task, the instruction, it was recorded with.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from benchtop_sim.tasks.sort import SORT_COLOURS, SORT_HELD_OUT_INSTRUCTIONS, SORT_INSTRUCTIONS

WORD = re.compile(r"[a-z]+")


def words(sentence: str) -> list[str]:
    """The lower-case words of `sentence`, without punctuation or the `{colour}` slot."""
    return WORD.findall(sentence.replace("{colour}", "").lower())


def vocabulary(templates: tuple[str, ...]) -> set[str]:
    """Every word the templates use, apart from the colour."""
    return {word for template in templates for word in words(template)}


def wordings() -> None:
    """Print both sets of templates and, for each paraphrase, the words training never used."""
    known = vocabulary(SORT_INSTRUCTIONS)
    total = len(SORT_INSTRUCTIONS) * len(SORT_COLOURS)
    print(f"Training wordings: {len(SORT_INSTRUCTIONS)} templates × {len(SORT_COLOURS)} colours = {total}")
    for template in SORT_INSTRUCTIONS:
        print(f"  {template}")
    print(f"  {len(known)} words besides the colour: {', '.join(sorted(known))}")
    print()
    width = max(len(template) for template in SORT_HELD_OUT_INSTRUCTIONS) + 2
    print(f"{'Held-out paraphrases (never demonstrated)':<{width + 2}}new words")
    for template in SORT_HELD_OUT_INSTRUCTIONS:
        new = [word for word in words(template) if word not in known]
        print(f"  {template:<{width}}{', '.join(dict.fromkeys(new)) or '(none)'}")
    print()
    print(f"Colour words: {', '.join(SORT_COLOURS)}. Every instruction names exactly one.")


def named(instruction: str) -> str:
    """The colour an instruction names."""
    colours = [word for word in words(instruction) if word in SORT_COLOURS]
    if len(colours) != 1:
        print(
            f"The task {instruction!r} names {len(colours)} of the colours {', '.join(SORT_COLOURS)}, so "
            "this is not a `sort` dataset. Record one with: "
            "uv run benchtop demo sort --episodes 16 --cameras none --out outputs/recorded"
        )
        raise SystemExit(1)
    return colours[0]


def coverage(root: Path) -> None:
    """Print how many episodes of a recorded `sort` dataset demonstrate each colour and wording."""
    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not files:
        print(
            f"No episode metadata under {root / 'meta' / 'episodes'}. Record a dataset first: "
            "uv run benchtop demo sort --episodes 16 --cameras none --out outputs/recorded"
        )
        raise SystemExit(1)
    episodes = pd.concat([pd.read_parquet(path, columns=["tasks"]) for path in files])
    tasks = [str(task) for listed in episodes["tasks"] for task in listed]
    counts = Counter(tasks)
    training = {template.format(colour=colour) for template in SORT_INSTRUCTIONS for colour in SORT_COLOURS}
    trained = set(counts) & training  # a held-out wording is not one of the training instructions
    print(
        f"Dataset {root}: {len(tasks)} episodes, {len(trained)} of the {len(training)} training instructions"
    )
    print(f"  {'colour':<8}{'episodes':>9}{'wordings':>12}")
    for colour in SORT_COLOURS:
        mine = {task: n for task, n in counts.items() if named(task) == colour}
        wordings = len(set(mine) & trained)
        print(f"  {colour:<8}{sum(mine.values()):>9}{wordings:>7} of {len(SORT_INSTRUCTIONS)}")
    missing = sorted(training - set(counts))
    print(f"  never demonstrated: {len(missing)}")
    for task in missing:
        print(f"    {task}")
    unknown = sorted(set(counts) - training)
    if unknown:
        print(f"  not a training instruction: {', '.join(unknown)}")


if __name__ == "__main__":
    wordings()
    if len(sys.argv) > 1:
        print()
        coverage(Path(sys.argv[1]))
