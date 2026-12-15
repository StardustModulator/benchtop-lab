# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P6 lesson's shape: six chapters, index, common failures, navigation, figures and the project README."""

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
SNIPPET: Final = re.compile(r'^--8<-- "(?P<path>[^"]+)"$', re.M)
PRIMERS: Final = ("vision-language-action.md", "fine-tuning-and-lora.md")


def test_six_chapters_an_index_and_common_failures() -> None:
    assert [p.name[:2] for p in CHAPTERS] == ["01", "02", "03", "04", "05", "06"]
    assert {p.name for p in PAGES} == {p.name for p in CHAPTERS} | {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(text)
    assert match, page.name
    meta = yaml.safe_load(match["body"])
    assert meta["title"].startswith("P6 · ")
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
    concepts = (ROOT / "docs" / "concepts" / "index.md").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p6_language_in_the_loop/{page.name}" in nav, page.name
    for primer in PRIMERS:
        assert (ROOT / "docs" / "concepts" / primer).is_file(), primer
        assert f"concepts/{primer}" in nav, primer
        assert f"]({primer})" in concepts, primer
    projects = (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")
    assert "](p6_language_in_the_loop/index.md)" in projects


def test_the_readme_lists_every_chapter_and_every_script() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name
    for script in sorted(PROJECT.glob("*.py")) + sorted(PROJECT.glob("*.yaml")):
        assert f"`{script.name}`" in readme, script.name


def test_every_figure_is_inlined_once_in_a_numbered_captioned_figure() -> None:
    used = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        snippets = SNIPPET.findall(text)
        for path in snippets:
            assert (ROOT / path).is_file(), path
            used.append(path)
        assert text.count('<figure class="chart-figure">') == len(snippets), page.name
        assert text.count("<figcaption id=") == len(snippets), page.name
    on_disk = [
        f"projects/p6_language_in_the_loop/lesson/figures/{p.name}" for p in (LESSON / "figures").iterdir()
    ]
    assert sorted(used) == sorted(on_disk), "every figure is used once, and every used figure is committed"


def test_figures_are_accessible_svg_without_colours_of_their_own() -> None:
    for svg in (LESSON / "figures").glob("*.svg"):
        text = svg.read_text(encoding="utf-8")
        assert text.startswith('<svg class="chart"')
        assert 'role="img"' in text
        assert "<title id=" in text
        assert "<desc id=" in text
        assert not re.search(r'(fill|stroke)="#', text), "colours come from the site's tokens"


def test_the_provisional_bars_say_so() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    assert '!!! warning "The three success bars are provisional"' in index
    assert "provisional" in (PROJECT / "README.md").read_text(encoding="utf-8")


def test_anchors_into_common_failures_exist() -> None:
    failures = (LESSON / "common-failures.md").read_text(encoding="utf-8")
    anchors = set(re.findall(r"\{ #([a-z0-9-]+) \}", failures))
    linked = set()
    for page in PAGES:
        for anchor in re.findall(r"common-failures\.md#([a-z0-9-]+)", page.read_text(encoding="utf-8")):
            assert anchor in anchors, f"{page.name} links #{anchor}"
            linked.add(anchor)
    assert linked, "the chapters point into common failures"


def test_chapter_5_names_the_notebooks_real_run_folder_and_logging_flags() -> None:
    # ROOT is only the BENCHTOP_NOTEBOOK_ROOT override (empty by default); the run folder is plan.root.
    # The "every 100 steps" log lines come from the notebook's --log_freq; LeRobot's default is 200.
    page = (LESSON / "05-train-on-a-gpu.md").read_text(encoding="utf-8")
    assert "`ROOT`" not in page
    assert "`plan.root`" in page
    assert "--log_freq=100" in page
