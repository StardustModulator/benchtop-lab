# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every lesson output block marked `<!-- benchtop:output reference/<file> -->` comes from a recorded run.

`reference/` holds the outputs of the reference run the lesson quotes (CLAUDE.md: every number in a lesson
comes from a real run recorded in the repository). A marked block must appear in its record line by line
and in order; a line of only `⋮` stands for lines left out, and `...` inside a line for text left out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]
REFERENCE: Final = PROJECT / "reference"
MARKER: Final = re.compile(
    r"^(?P<indent>[ ]*)<!-- benchtop:output (?P<path>\S+) -->\n"
    r"(?P=indent)```text\n(?P<body>.*?)^(?P=indent)```$",
    re.M | re.S,
)


def _blocks() -> list[tuple[str, str, str]]:
    found = []
    for page in sorted((PROJECT / "lesson").glob("*.md")):
        for match in MARKER.finditer(page.read_text(encoding="utf-8")):
            body = "".join(line.removeprefix(match["indent"]) for line in match["body"].splitlines(True))
            found.append((page.name, match["path"], body))
    return found


def _pattern(line: str) -> re.Pattern[str]:
    """`...` stands for any text, the spaces around it included (LeRobot's logs shorten paths too)."""
    return re.compile(".*?".join(re.escape(part) for part in re.split(r" ?\.\.\. ?", line)))


def _unmatched(block: str, record: str) -> str | None:
    """The first block line not found in `record` after the previous one, or `None` if all are."""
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


def test_the_marked_blocks_cover_the_recorded_outputs() -> None:
    marked = {(page, path) for page, path, _ in _blocks()}
    assert {
        ("05-look-inside-the-dataset.md", "reference/tour_dataset.txt"),
        ("05-look-inside-the-dataset.md", "reference/data-check.txt"),
        ("06-replay-an-episode.md", "reference/replay.log"),
        ("07-quiz-and-hand-in.md", "reference/grade.txt"),
        ("01-install.md", "reference/doctor.txt"),
        ("02-meet-the-so101.md", "reference/first_look.txt"),
        ("03-how-lerobot-sees-a-robot.md", "reference/lerobot_sim.txt"),
        ("03-how-lerobot-sees-a-robot.md", "reference/export-ls.txt"),
        ("04-record-five-demonstrations.md", "reference/teleop-script.txt"),
        ("06-replay-an-episode.md", "reference/step_time.txt"),
    } <= marked


@pytest.mark.parametrize(("page", "path", "body"), _blocks(), ids=lambda value: str(value)[:40])
def test_a_marked_block_is_the_recorded_output(page: str, path: str, body: str) -> None:
    record = PROJECT / path
    assert record.is_file(), f"{page} quotes {path}, which is not in the repository"
    missing = _unmatched(body, record.read_text(encoding="utf-8"))
    assert missing is None, f"{page}: {missing!r} is not in {path} (in order)"


def test_the_matcher_needs_every_line_in_order() -> None:
    record = "a 1\nINFO 2026-12-05 x.py:1 b\nc 3\n"
    assert _unmatched("a 1\n⋮\nc 3\n", record) is None
    assert _unmatched("INFO ... x.py:1 b\n", record) is None
    assert _unmatched("c 3\na 1\n", record) == "a 1"
    assert _unmatched("a 2\n", record) == "a 2"


def test_the_recorded_grade_is_the_one_chapter_7_explains() -> None:
    """The reference hand-in (a key script) earns Merit: everything but the by-hand episodes."""
    results = json.loads((REFERENCE / "results.json").read_text(encoding="utf-8"))
    checks = json.loads((REFERENCE / "checks.json").read_text(encoding="utf-8"))
    assert results["grade"]["level"] == "merit"
    assert results["policies"] == []
    unmet = [c["criterion"].get("check") for c in results["grade"]["criteria"] if not c["met"]]
    assert unmet == ["dataset_by_hand"]
    assert checks == {
        "dataset_by_hand": 0,
        "dataset_episodes": 5,
        "dataset_errors": 0,
        "dataset_score": 97,
        "doctor_failures": 0,
        "quiz_score": 100,
        "replay_steps": 92,
    }
    recording = json.loads((REFERENCE / "reach-script-recording.json").read_text(encoding="utf-8"))
    assert [episode["frames"] for episode in recording["episodes"]] == [92, 126, 70, 103, 50]
    assert {episode["input"] for episode in recording["episodes"]} == {"script"}
    doctor = json.loads((REFERENCE / "doctor.json").read_text(encoding="utf-8"))
    statuses = [result["status"] for result in doctor["results"]]
    assert (statuses.count("pass"), statuses.count("skip")) == (10, 1)
