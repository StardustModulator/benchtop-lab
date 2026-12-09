# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P7 lesson's shape: five chapters, index, common failures, navigation, the README and rubric."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pytest
import yaml

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import CheckCriterion, ReflectionCriterion

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
LESSON: Final = PROJECT / "lesson"
PAGES: Final = sorted(LESSON.glob("*.md"))
CHAPTERS: Final = sorted(LESSON.glob("0[1-5]-*.md"))
LICENCE_LINE: Final = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER: Final = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)


def test_five_chapters_an_index_and_common_failures() -> None:
    assert [p.name[:2] for p in CHAPTERS] == ["01", "02", "03", "04", "05"]
    assert {p.name for p in PAGES} == {p.name for p in CHAPTERS} | {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(text)
    assert match, page.name
    meta = yaml.safe_load(match["body"])
    assert meta["title"].startswith("P7 · ")
    assert 60 <= len(meta["description"]) <= 320
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    assert "{ .lead }" in text
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.M | re.S)  # a `# comment` in a code block is no h1
    assert len(re.findall(r"^# ", prose, re.M)) == 1


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_every_chapter_predicts_before_it_runs(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    words = ('!!! question "Predict"', "**Run.**", "**Explain.**")
    predict, run, explain = (text.find(word) for word in words)
    assert -1 < predict < run < explain, page.name


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_every_chapter_ends_with_what_you_keep(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    assert text.rstrip().rsplit("\n## ", 1)[-1].startswith("You keep")


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-5]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_lesson_page_is_in_the_site_navigation_once() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert nav.count(f"projects/p7_debugging_clinic/{page.name}") == 1, page.name
    projects = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    assert "(p7_debugging_clinic/index.md)" in projects


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_the_index_states_the_rubrics_numbers() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    rubric = load_rubric(PROJECT / "rubric.yaml")
    criteria = [criterion for _, criterion in rubric.grades.by_level()]
    values = {c.check: c.value for c in criteria if isinstance(c, CheckCriterion)}
    words = {c.reflection: c.min_words for c in criteria if isinstance(c, ReflectionCriterion)}
    assert f"At least {values['diagnoses_correct']:.0f} of your 6 diagnoses right" in index
    assert "Evidence of at least 30&nbsp;words for each of the 6" in index
    assert f"for at least {values['fixes_restored']:.0f} cases" in index
    assert f"At least {values['fixes_described']:.0f} fixes described in 20&nbsp;words" in index
    assert f"(≥ {words['method']}&nbsp;words)" in index
    assert f"(≥ {words['new_case']}&nbsp;words)" in index
    assert "within 10 percentage points" in index


def test_the_lesson_never_suggests_seed_0_for_a_learners_own_cases() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    assert "**except 0**" in index
    chapter = (LESSON / "01-your-six-cases.md").read_text(encoding="utf-8")
    assert "Use your own seed in place of `0`" in chapter
