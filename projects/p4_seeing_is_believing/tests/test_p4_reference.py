# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every output and measurement the P4 lesson quotes comes from a run recorded in `reference/`.

A block marked `<!-- benchtop:output reference/<file> -->` must appear in its record line by line and in
order (a line of only `⋮` stands for lines left out, `...` inside a line for text left out, as in P0). The
pixel-change numbers in chapters 3 and 5 and in the shortcut-learning primer must equal
`reference/pixel-change.json`, and the ACT sizes in chapter 2 and the encoder primer `reference/act-size.txt`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
LESSON: Final = PROJECT / "lesson"
REFERENCE: Final = PROJECT / "reference"
MARKER: Final = re.compile(
    r"^<!-- benchtop:output (?P<path>\S+) -->\n```text\n(?P<body>.*?)^```$", re.M | re.S
)
ROW: Final = re.compile(
    r"^\| (?P<change>`?[a-z_ ]+`?) \| (?P<severity>[1-3–]) "
    r"\| (?P<f_mean>[\d.]+) \| (?P<f_share>[\d.]+)&nbsp;% "
    r"\| (?P<w_mean>[\d.]+) \| (?P<w_share>[\d.]+)&nbsp;% \|$",
    re.M,
)


def _changes() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((REFERENCE / "pixel-change.json").read_text(encoding="utf-8"))
    return data["changes"]  # type: ignore[no-any-return]


def _text(*parts: str) -> str:
    path = ROOT.joinpath(*parts) if parts[0] == "docs" else LESSON.joinpath(*parts)
    return path.read_text(encoding="utf-8")


def _blocks() -> list[tuple[str, str, str]]:
    return [
        (page.name, match["path"], match["body"])
        for page in sorted(LESSON.glob("*.md"))
        for match in MARKER.finditer(page.read_text(encoding="utf-8"))
    ]


def _pattern(line: str) -> re.Pattern[str]:
    return re.compile(".*?".join(re.escape(part) for part in re.split(r" ?\.\.\. ?", line)))


def _unmatched(block: str, record: str) -> str | None:
    lines = [line.rstrip() for line in record.splitlines()]
    at = 0
    for line in block.splitlines():
        wanted = line.rstrip()
        if wanted.strip() in {"", "⋮"}:
            continue
        pattern = _pattern(wanted)
        while at < len(lines) and not pattern.fullmatch(lines[at]):
            at += 1
        if at == len(lines):
            return wanted
        at += 1
    return None


def test_every_recorded_output_is_quoted() -> None:
    quoted = {path for _, path, _ in _blocks()}
    recorded = {f"reference/{p.name}" for p in REFERENCE.glob("*.txt")}
    assert quoted == recorded


@pytest.mark.parametrize(("page", "path", "body"), _blocks(), ids=lambda v: str(v)[:40])
def test_a_marked_block_appears_in_its_record(page: str, path: str, body: str) -> None:
    record = (PROJECT / path).read_text(encoding="utf-8")
    assert _unmatched(body, record) is None, f"{page}: not in {path}: {_unmatched(body, record)!r}"


def test_the_block_matcher_rejects_text_that_was_not_recorded() -> None:
    assert _unmatched("seed 0\n⋮\nseed 2", "seed 0\nseed 1\nseed 2") is None
    assert _unmatched("seed 2\nseed 0", "seed 0\nseed 1\nseed 2") == "seed 0"
    assert _unmatched("Saved ... to out", "Saved 10 episodes to out") is None
    assert _unmatched("Saved 11 episodes", "Saved 10 episodes") == "Saved 11 episodes"


def test_the_chapter_5_table_is_the_measurement() -> None:
    changes = _changes()
    rows = list(ROW.finditer(_text("05-shortcuts-and-robustness.md")))
    names = {"another episode": "another_episode", "augmentation": "augmentation"}
    seen = set()
    for row in rows:
        change = row["change"].strip("`")
        key = names.get(change, f"{change}:{row['severity']}")
        expected = changes[key]
        assert float(row["f_mean"]) == expected["front"]["mean_abs"], key
        assert float(row["w_mean"]) == expected["wrist"]["mean_abs"], key
        assert float(row["f_share"]) == pytest.approx(100 * expected["front"]["visible_share"]), key
        assert float(row["w_share"]) == pytest.approx(100 * expected["wrist"]["visible_share"]), key
        seen.add(key)
    assert seen == set(changes), "the table shows every measured row"


def test_numbers_quoted_in_prose_are_the_measurement() -> None:
    changes = _changes()
    augmentation = _text("03-augmentation.md")
    for value in (
        changes["augmentation"]["front"]["mean_abs"],
        changes["another_episode"]["front"]["mean_abs"],
        changes["lighting:2"]["front"]["mean_abs"],
    ):
        assert f"{value}" in augmentation, value
    primer = _text("docs", "concepts", "shortcut-learning.md")
    for family in ("lighting", "textures", "camera_pose", "distractors"):
        share = 100 * changes[f"{family}:2"]["front"]["visible_share"]
        assert f"| `{family}` | {share:.1f}&nbsp;% |" in primer, family


def test_act_sizes_quoted_are_the_recorded_ones() -> None:
    record = (REFERENCE / "act-size.txt").read_text(encoding="utf-8")
    patterns = (r"whole policy\s+([\d.]+) M", r"trunk\s+([\d.]+) M", r"= (\d+) tokens")
    total, trunk, tokens = (re.search(pattern, record) for pattern in patterns)
    assert total
    assert trunk
    assert tokens
    for text in (_text("02-how-a-policy-sees.md"), _text("docs", "concepts", "visual-encoders.md")):
        assert f"{trunk[1]}&nbsp;M" in text
        assert f"{total[1]}&nbsp;M" in text
        assert f"{2 * int(tokens[1]) + 2}" in text  # two cameras, the state and the latent


@pytest.mark.slow
def test_act_size_still_prints_the_recorded_numbers() -> None:
    """A LeRobot upgrade that changes ACT's size or token count must update chapter 2 and the primer."""
    result = subprocess.run(
        [sys.executable, str(PROJECT / "act_size.py")],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    assert result.stdout == (REFERENCE / "act-size.txt").read_text(encoding="utf-8")
