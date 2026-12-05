# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P0 lesson pages follow the lesson-writing structure and stay in the site navigation."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LESSON = PROJECT / "lesson"
PAGES = sorted(LESSON.glob("*.md"))
CHAPTERS = sorted(LESSON.glob("0[1-7]-*.md"))
LICENCE_LINE = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)


def _front_matter(page: Path) -> dict[str, object]:
    match = FRONT_MATTER.match(page.read_text(encoding="utf-8"))
    assert match is not None, f"{page.name} has no front matter"
    data = yaml.safe_load(match["body"])
    assert isinstance(data, dict)
    return data


def test_seven_chapters_an_index_and_common_failures() -> None:
    assert len(CHAPTERS) == 7
    assert {p.name for p in PAGES} - {p.name for p in CHAPTERS} == {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    meta = _front_matter(page)
    assert str(meta["title"]).startswith("P0 ·")
    assert len(str(meta["description"])) >= 40
    text = page.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    body = re.sub(r"```.*?```", "", text, flags=re.S)
    assert len(re.findall(r"^# ", body, re.M)) == 1


@pytest.mark.parametrize(
    "page", [p for p in CHAPTERS if p.name[:2] in {"01", "02", "04", "05", "06"}], ids=lambda p: p.name
)
def test_chapters_with_an_experiment_predict_before_they_run(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    predict, run, explain = (
        text.find(word) for word in ('!!! question "Predict"', "**Run.**", "**Explain.**")
    )
    assert -1 < predict < run < explain, page.name


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-7]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_lesson_page_is_in_the_site_navigation() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p0_setup/{page.name}" in nav, page.name


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name
