# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every output the P7 lesson quotes is a recorded run in reference/, and its prose agrees with the records.

A block marked `<!-- benchtop:output reference/<file> -->` must appear in its record line by line and in
order (a line of only `⋮` stands for lines left out, `...` inside a line for text left out, as in P0, P4 and
P5). The worked example's answer key, sheet and reflections must be what the lesson says they are.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pytest

from benchtop_grade.scoring import count_words
from benchtop_lab.clinic import FAULTS, assign
from benchtop_lab.clinic.diagnosis import EVIDENCE_WORDS, FIX_WORDS, load_sheet, mark

PROJECT: Final = Path(__file__).resolve().parents[1]
LESSON: Final = PROJECT / "lesson"
REFERENCE: Final = PROJECT / "reference"
MARKED: Final = re.compile(
    r"^<!-- benchtop:output (?P<path>\S+) -->\n```text\n(?P<body>.*?)^```$", re.M | re.S
)
WORKED: Final = {  # the worked example's key, as chapters 2 and 3 diagnose it
    "case-1": "leader-in-view",
    "case-2": "wrong-fps",
    "case-3": "mixed-strategies",
    "case-4": "calibration-offset",
    "case-5": "action-lag",
    "case-6": "stale-stats",
}


def _record(name: str) -> str:
    return (REFERENCE / name).read_text(encoding="utf-8")


def _page(name: str) -> str:
    return (LESSON / name).read_text(encoding="utf-8")


def _blocks() -> list[tuple[str, str, str]]:
    return [
        (page.name, match["path"], match["body"])
        for page in sorted(LESSON.glob("*.md"))
        for match in MARKED.finditer(page.read_text(encoding="utf-8"))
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


def test_every_recorded_output_is_quoted_or_summarised() -> None:
    quoted = {path for _, path, _ in _blocks()}
    recorded = {f"reference/{p.name}" for p in REFERENCE.glob("*.txt")}
    summarised = {f"reference/doctor-seed0-case-{n}.txt" for n in (1, 2, 3)}  # chapter 2's table
    assert quoted | summarised == recorded


@pytest.mark.parametrize(("page", "path", "body"), _blocks(), ids=lambda v: str(v)[:40])
def test_a_marked_block_appears_in_its_record(page: str, path: str, body: str) -> None:
    record = (PROJECT / path).read_text(encoding="utf-8")
    assert _unmatched(body, record) is None, f"{page}: not in {path}: {_unmatched(body, record)!r}"


def test_the_block_matcher_rejects_text_that_was_not_recorded() -> None:
    assert _unmatched("seed 0\n⋮\nseed 2", "seed 0\nseed 1\nseed 2") is None
    assert _unmatched("seed 2\nseed 0", "seed 0\nseed 1\nseed 2") == "seed 0"
    assert _unmatched("seed 3", "seed 0\nseed 1") == "seed 3"


def test_the_worked_example_key_is_seed_0s() -> None:
    assert {case.label: case.fault.id for case in assign(0)} == WORKED


def test_chapter_2s_table_is_the_doctors_reports() -> None:
    chapter = _page("02-start-with-the-doctor.md")
    for n in range(1, 7):
        record = _record(f"doctor-seed0-case-{n}.txt")
        frames = re.search(r"50 episodes · ([\d,]+) frames", record)
        score = re.search(r"Score (\d+)/100", record)
        assert frames
        assert score
        row = re.search(rf"^\| case-{n} \| ([\d,]+) \| (\d+) \| (.*) \|$", chapter, re.M)
        assert row, n
        assert (row[1], row[2]) == (frames[1], score[1]), n
        warnings = re.findall(r"▲ warning  (D\d+ · .*)$", record, re.M)
        if warnings:
            assert row[3] == f"▲ {warnings[0]}"
        else:
            assert row[3].startswith("nothing wrong")
    assert "Where the tracker starts" in _record("doctor-seed0-case-1.txt")
    for n in range(2, 7):
        assert "Where the tracker starts" not in _record(f"doctor-seed0-case-{n}.txt")


def test_the_prose_numbers_are_the_records() -> None:
    probes = _record("probes-seed0.txt")
    rows = {line.split()[0]: line.split()[1:] for line in probes.splitlines()[2:]}
    assert rows["case-2"][1:4] == ["130", "4.3", "172"]
    assert rows["case-1"][5] == "218"
    assert rows["case-3"][4] == "40"
    others = [int(rows[f"case-{n}"][4]) for n in (1, 2, 4, 5, 6)]
    assert (min(others), max(others)) == (2, 6)
    speeds = [int(rows[f"case-{n}"][3]) for n in (1, 4, 5, 6)]
    assert (min(speeds), max(speeds)) == (85, 91)
    chapter = _page("03-when-the-doctor-is-silent.md")
    for text in (
        "130 frames",
        "4.3 seconds",
        "172°/s",
        "85–91°/s",
        "40&nbsp;%",
        "2–6&nbsp;%",
        "218&nbsp;mm",
        "131°/s",
    ):
        assert text in chapter, text
    episodes = _record("probes-seed0-case-3-episodes.txt").splitlines()
    wide = [int(line.split()[0]) for line in episodes[1:-1] if line.endswith("yes")]
    assert len(wide) == 20
    assert all(index % 2 == 1 for index in wide)  # "every wide grasp is on an odd-numbered episode"
    assert episodes[-1].endswith(", ".join(map(str, wide)))
    assert "wide grasps: 1 of 50 episodes: 48" in _record("probes-seed0-case-4-episodes.txt")
    assert "Every wide grasp is on an odd-numbered episode" in chapter
    assert round(130 / 15, 1) == 8.7 == float(rows["case-1"][2])
    assert 85 <= 172 / 2 <= 91
    for numerator, denominator in ((52.835, 0.922), (62.886, 1.098), (33.173, 0.579)):
        assert f"{numerator}" in _record("doctor-seed0-case-6.txt")
        assert round(numerator / denominator, 1) == 57.3
    assert "62.886 / 1.098 and 33.173 / 0.579 give the same 57.3" in _page("02-start-with-the-doctor.md")
    assert "52.835" in _record("doctor-seed0-case-6.txt")
    assert abs(52.835 / 0.922 - 57.3) < 0.05
    assert "98" in re.findall(r"Score (\d+)/100", _record("doctor-seed0-case-6.txt"))
    assert "real\t1m36.532s" in _record("generate-seed0.txt")
    assert "178 words ≥ 150" in _record("grade-seed0.txt")
    assert "178-word `method` section" in _page("05-write-up-and-hand-in.md")


def test_the_worked_sheet_is_right_complete_and_graded_as_recorded() -> None:
    sheet = load_sheet(REFERENCE / "worked-sheet-seed0.yaml")
    marking = mark(sheet)
    assert {case.label: case.answer.id for case in marking.cases if case.answer} == WORKED
    assert marking.correct == marking.explained(EVIDENCE_WORDS) == marking.fixes_described(FIX_WORDS) == 6
    reflections = (REFERENCE / "worked-reflections-seed0.md").read_text(encoding="utf-8")
    method = reflections.split("## method", 1)[1]
    assert count_words(method) == 178
    assert set(WORKED.values()) <= set(FAULTS)
    grade = _record("grade-seed0.txt")
    assert "Grade: ✓ Pass" in grade
    assert "6 of 6 diagnoses in outputs/diagnoses.yaml match the answer key for" in grade
    chapter = _page("05-write-up-and-hand-in.md")
    entry = re.search(r"```yaml\n(  case-5:.*?)```", chapter, re.S)
    assert entry
    assert entry[1] in (REFERENCE / "worked-sheet-seed0.yaml").read_text(encoding="utf-8")
