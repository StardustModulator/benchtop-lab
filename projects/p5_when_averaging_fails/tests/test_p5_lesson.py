# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P5 lesson's shape: six chapters, index, common failures, navigation, figures and the project README."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pytest
import yaml

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
LESSON: Final = PROJECT / "lesson"
PAGES: Final = sorted(LESSON.glob("*.md"))
CHAPTERS: Final = sorted(LESSON.glob("0[1-6]-*.md"))
LICENCE_LINE: Final = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER: Final = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
SNIPPET: Final = re.compile(
    r'^--8<-- "(?P<path>projects/p5_when_averaging_fails/lesson/figures/[\w-]+\.svg)"$', re.M
)
FIGURE: Final = re.compile(
    r'<figure class="chart-figure">\n<div class="chart-scroll" tabindex="0" role="region" '
    r'aria-labelledby="(?P<id>[\w-]+)">\n--8<-- "(?P<path>[^"]+)"\n</div>\n'
    r'<figcaption id="(?P<caption>[\w-]+)">(?P<text>.*?)</figcaption>\n</figure>',
    re.S,
)
PRIMERS: Final = ("multimodal-actions.md", "diffusion-policy.md")


def test_six_chapters_an_index_and_common_failures() -> None:
    assert [p.name[:2] for p in CHAPTERS] == ["01", "02", "03", "04", "05", "06"]
    assert {p.name for p in PAGES} == {p.name for p in CHAPTERS} | {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(text)
    assert match, page.name
    meta = yaml.safe_load(match["body"])
    assert meta["title"].startswith("P5 · ")
    assert 60 <= len(meta["description"]) <= 320
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    assert "{ .lead }" in text
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.M | re.S)  # a `# comment` in a code block is no h1
    assert len(re.findall(r"^# ", prose, re.M)) == 1


@pytest.mark.parametrize("page", [p for p in CHAPTERS if p.name[:2] != "06"], ids=lambda p: p.name)
def test_chapters_with_an_experiment_predict_before_they_run(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    words = ('!!! question "Predict"', "**Run.**", "**Explain.**")
    predict, run, explain = (text.find(word) for word in words)
    assert -1 < predict < run < explain, page.name


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-6]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_lesson_page_and_primer_is_in_the_site_navigation() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p5_when_averaging_fails/{page.name}" in nav, page.name
    concepts = (ROOT / "docs" / "concepts" / "index.md").read_text(encoding="utf-8")
    for primer in PRIMERS:
        assert f"concepts/{primer}" in nav, primer
        assert f"]({primer})" in concepts, primer
    assert "](p5_when_averaging_fails/index.md)" in (ROOT / "docs" / "projects" / "index.md").read_text(
        encoding="utf-8"
    )


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_every_figure_is_committed_used_once_and_captioned() -> None:
    used: list[str] = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        figures = list(FIGURE.finditer(text))
        assert len(figures) == len(SNIPPET.findall(text)), f"{page.name}: a figure without its frame"
        for figure in figures:
            assert figure["id"] == figure["caption"], page.name
            assert (ROOT / figure["path"]).is_file(), figure["path"]
            assert "Data: <code>reference/blends.json</code>" in figure["text"], figure["path"]
            used.append(figure["path"])
    on_disk = sorted(
        f"projects/p5_when_averaging_fails/lesson/figures/{p.name}" for p in (LESSON / "figures").glob("*")
    )
    assert sorted(used) == on_disk, "every figure is used exactly once, and every used figure is committed"


@pytest.mark.parametrize("figure", sorted((LESSON / "figures").glob("*.svg")), ids=lambda p: p.name)
def test_every_figure_has_an_accessible_title_and_description(figure: Path) -> None:
    svg = figure.read_text(encoding="utf-8")
    assert svg.startswith('<svg class="chart"')
    assert 'role="img"' in svg
    labelled = re.search(r'aria-labelledby="([\w-]+) ([\w-]+)"', svg)
    assert labelled
    for element, ident in zip(("title", "desc"), labelled.groups(), strict=True):
        assert f'<{element} id="{ident}">' in svg, element
    description = re.search(r"<desc[^>]*>(.*?)</desc>", svg, re.S)
    assert description
    assert len(description[1].split()) >= 25
    assert "style=" not in svg  # colours come from the site's style sheet, so the figure follows the theme


def test_the_provisional_bars_say_so() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    assert '!!! warning "The success and route-share bars are provisional"' in index
    assert "provisional" in (PROJECT / "README.md").read_text(encoding="utf-8")


def test_anchors_into_common_failures_exist() -> None:
    failures = (LESSON / "common-failures.md").read_text(encoding="utf-8")
    anchors = set(re.findall(r"\{ #([a-z0-9-]+) \}", failures))
    linked = [
        (page.name, anchor)
        for page in PAGES
        for anchor in re.findall(r"common-failures\.md#([a-z0-9-]+)", page.read_text(encoding="utf-8"))
    ]
    assert linked, "the chapters point to their failures"
    for name, anchor in linked:
        assert anchor in anchors, f"{name} links #{anchor}"
