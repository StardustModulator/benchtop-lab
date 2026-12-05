# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P2 lesson follows the lesson-writing structure, stays in the site navigation, and its numbers hold.

The planted-problem chapters quote the dataset doctor's findings on `benchtop data broken` datasets; those
datasets are deterministic, so the quoted episodes and score are re-derived here and must not drift.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from benchtop_data import diagnose
from benchtop_data.broken import PROBLEMS, broken_dataset

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LESSON = PROJECT / "lesson"
PAGES = sorted(LESSON.glob("*.md"))
CHAPTERS = sorted(LESSON.glob("0[1-7]-*.md"))
PRIMERS = ("coverage-and-consistency.md", "averaging-demonstrations.md")
LICENCE_LINE = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
CODE_BLOCK = re.compile(r"^```(?P<lang>\w*)\n(?P<body>.*?)^```", re.S | re.M)
BROKEN_COMMAND = re.compile(r"benchtop data broken ((?:[a-z]+-[a-z-]+ ?)+)--out")


def _front_matter(page: Path) -> dict[str, object]:
    match = FRONT_MATTER.match(page.read_text(encoding="utf-8"))
    assert match is not None, f"{page.name} has no front matter"
    data = yaml.safe_load(match["body"])
    assert isinstance(data, dict)
    return data


def _blocks(page: Path, lang: str) -> list[str]:
    return [m["body"] for m in CODE_BLOCK.finditer(page.read_text(encoding="utf-8")) if m["lang"] == lang]


def _chapter(prefix: str) -> Path:
    return next(p for p in CHAPTERS if p.name.startswith(prefix))


def test_seven_chapters_an_index_and_common_failures() -> None:
    assert len(CHAPTERS) == 7
    assert {p.name for p in PAGES} - {p.name for p in CHAPTERS} == {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    meta = _front_matter(page)
    assert str(meta["title"]).startswith("P2 ·")
    assert len(str(meta["description"])) >= 40
    text = page.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    body = CODE_BLOCK.sub("", text)
    assert len(re.findall(r"^# ", body, re.M)) == 1


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_every_chapter_predicts_before_it_runs_and_explains_after(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    predict, run, explain = (text.find(word) for word in ('!!! question "Predict"', "**Run", "**Explain.**"))
    assert -1 < predict < run < explain, page.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_python_block_compiles(page: Path) -> None:
    for number, source in enumerate(_blocks(page, "python")):
        compile(source, f"{page.name}[{number}]", "exec")


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-7]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_chapter_links_the_next_one() -> None:
    for page, following in itertools.pairwise(CHAPTERS):
        assert f"]({following.name})" in page.read_text(encoding="utf-8"), page.name


def test_every_lesson_page_and_primer_is_in_the_site_navigation() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p2_demonstrations/{page.name}" in nav, page.name
    concepts = (ROOT / "docs" / "concepts" / "index.md").read_text(encoding="utf-8")
    for primer in PRIMERS:
        assert (ROOT / "docs" / "concepts" / primer).is_file(), primer
        assert f"concepts/{primer}" in nav, primer
        assert f"]({primer})" in concepts, primer


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_every_planted_problem_the_lesson_names_exists() -> None:
    texts = [page.read_text(encoding="utf-8") for page in PAGES]
    commands = [m.group(1).split() for text in texts for m in BROKEN_COMMAND.finditer(text)]
    assert commands, "the lesson plants no problems"
    for names in commands:
        assert set(names) <= set(PROBLEMS), names


def test_the_diagnosis_example_uses_real_problem_names_and_their_checks() -> None:
    examples = [b for b in _blocks(_chapter("07"), "yaml") if b.lstrip().startswith("problems:")]
    assert len(examples) == 1
    diagnosis = yaml.safe_load(examples[0])
    assert len(diagnosis["problems"]) == 3
    for entry in diagnosis["problems"]:
        assert set(entry) == {"problem", "check", "episodes"}
        assert PROBLEMS[entry["problem"]].check_id == entry["check"], entry


def test_the_practice_diagnosis_matches_what_the_doctor_finds() -> None:
    """Chapter 7's practice dataset: one warning per planted problem, the quoted episodes, a score of 95."""
    planted = ("gripper-chatter", "same-place", "mixed-strategies")
    report = diagnose(broken_dataset(*planted).dataset)
    found = {f.check_id: tuple(f.episodes) for f in report.findings}
    assert found == {"D8": (10,), "D10": (2, 5, 9, 12, 18), "D11": ()}
    assert report.score == 95
    examples = [b for b in _blocks(_chapter("07"), "yaml") if b.lstrip().startswith("problems:")]
    diagnosis = yaml.safe_load(examples[0])
    assert {e["problem"] for e in diagnosis["problems"]} == set(planted)
    assert {e["check"]: tuple(e["episodes"]) for e in diagnosis["problems"]} == found


def test_the_averaging_example_holds() -> None:
    """Chapter 4 and the averaging primer: D10's minority group and the mean and median swings it quotes."""
    dataset = broken_dataset("mixed-strategies").dataset
    (finding,) = diagnose(dataset, only=["D10"]).findings
    minority = set(finding.episodes)
    assert minority == {2, 5, 8, 10, 19}
    points = np.linspace(0.0, 1.0, 11)
    pan = {}
    for episode in dataset.episodes:
        action = episode.get("action")
        assert action is not None
        action = action[:, 0]
        pan[episode.index] = np.interp(points, np.linspace(0.0, 1.0, len(action)), action)
    usual = np.mean([p for e, p in pan.items() if e not in minority], axis=0)
    everyone = np.stack(list(pan.values()))
    assert round(float(usual[2])) == -58
    assert round(float(everyone.mean(axis=0)[2])) == -29
    assert round(float(np.median(everyone, axis=0)[2])) == -55
