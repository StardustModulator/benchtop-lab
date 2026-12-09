# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Chapter 5 shows the P5 notebook's own commands, and its hand-in bundle matches the rubric's policies."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Final

from benchtop_grade.documents import load_rubric
from benchtop_lab.notebooks import display_command, get_recipe, plan_run

PROJECT: Final = Path(__file__).resolve().parents[1]
CHAPTER_5: Final = PROJECT / "lesson" / "05-train-both.md"


def _notebook_block() -> list[list[str]]:
    text = CHAPTER_5.read_text(encoding="utf-8")
    section = text[text.index("## The P5 notebook") :]
    block = re.search(r"```bash\n(.*?)```", section, re.S)
    assert block is not None
    joined = block.group(1).replace("\\\n", " ")
    return [shlex.split(line) for line in joined.splitlines() if line.strip() and not line.startswith("#")]


def test_chapter_5_shows_the_notebooks_five_commands_in_order() -> None:
    plan = plan_run(
        get_recipe("p5_diffusion"), Path("outputs"), device="cuda", precision="fp16", dry_run=False
    )
    shown = _notebook_block()
    assert [name for name, _ in plan.steps] == ["record", "strip", "train", "train-act", "grade"]
    assert len(shown) == len(plan.steps)
    for (name, command), words in zip(plan.steps, shown, strict=True):
        real = shlex.split(display_command(command))
        assert words[0] == real[0], name
        missing = [word for word in words if word not in real]
        assert not missing, f"chapter 5's {name} command has {missing}, which the notebook does not run"


def test_chapter_5_says_how_to_skip_act_and_unzip_the_bundle() -> None:
    text = CHAPTER_5.read_text(encoding="utf-8")
    assert "COMPARE = False" in text
    assert "unzip checkpoints.zip -d projects/p5_when_averaging_fails/outputs/" in text
    assert "{plan.root}" not in text, "no hand-written notebook cells any more"


def test_the_bundle_holds_one_folder_per_rubric_policy() -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    plan = plan_run(
        get_recipe("p5_diffusion"), Path("outputs"), device="cuda", precision="fp16", dry_run=False
    )
    assert plan.bundle is not None
    assert plan.bundle.name == "checkpoints.zip"
    assert sorted(plan.hand_in) == sorted(rubric.policies)
