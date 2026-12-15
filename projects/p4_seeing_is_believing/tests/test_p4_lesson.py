# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P4 lesson's shape: six chapters, index, common failures, navigation, figures and the project README."""

from __future__ import annotations

import re
import shlex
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
IMAGE: Final = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)\)")
PRIMERS: Final = ("visual-encoders.md", "shortcut-learning.md")


def test_six_chapters_an_index_and_common_failures() -> None:
    assert [p.name[:2] for p in CHAPTERS] == ["01", "02", "03", "04", "05", "06"]
    assert {p.name for p in PAGES} == {p.name for p in CHAPTERS} | {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(text)
    assert match, page.name
    meta = yaml.safe_load(match["body"])
    assert meta["title"].startswith("P4 · ")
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
        assert f"projects/p4_seeing_is_believing/{page.name}" in nav, page.name
    for primer in PRIMERS:
        assert f"concepts/{primer}" in nav, primer
        assert f"]({primer})" in (ROOT / "docs" / "concepts" / "index.md").read_text(encoding="utf-8")


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_every_image_exists_and_has_descriptive_alt_text_and_a_caption() -> None:
    seen = set()
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for match in IMAGE.finditer(text):
            assert (LESSON / match["src"]).is_file(), match["src"]
            assert len(match["alt"].split()) >= 25, f"{page.name}: alt text of {match['src']} is too short"
            seen.add(match["src"])
        assert text.count("<figure") == text.count("<figcaption>") == len(IMAGE.findall(text)), page.name
    on_disk = {f"figures/{p.name}" for p in (LESSON / "figures").glob("*.png")}
    assert seen == on_disk, "every figure is used, and every used figure is committed"


def test_the_provisional_bars_say_so() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    assert '!!! warning "The two success bars are provisional"' in index
    assert "provisional" in (PROJECT / "README.md").read_text(encoding="utf-8")


def test_anchors_into_common_failures_exist() -> None:
    failures = (LESSON / "common-failures.md").read_text(encoding="utf-8")
    anchors = set(re.findall(r"\{ #([a-z0-9-]+) \}", failures))
    for page in PAGES:
        for anchor in re.findall(r"common-failures\.md#([a-z0-9-]+)", page.read_text(encoding="utf-8")):
            assert anchor in anchors, f"{page.name} links #{anchor}"


def test_the_honest_note_says_no_trained_pair_was_graded() -> None:
    readme = " ".join((PROJECT / "README.md").read_text(encoding="utf-8").split())
    index = " ".join((LESSON / "index.md").read_text(encoding="utf-8").split())
    assert "**What has been run, honestly.**" in readme
    assert "**unverified**" in readme
    assert "no trained P4 pair has been graded" in readme
    assert "no trained P4 pair has been graded" in index


def _shell_commands(markdown: str) -> list[list[str]]:
    """Every command in the page's bash blocks, continuation lines joined and comments dropped."""
    commands: list[list[str]] = []
    for block in re.findall(r"```bash\n(.*?)```", markdown, re.S):
        joined = re.sub(r"\\\n\s*", " ", block)
        commands += [shlex.split(line) for line in joined.splitlines() if line and not line.startswith("#")]
    return commands


def test_chapter_4_shows_the_notebooks_exact_ablation_commands() -> None:
    from benchtop_lab.notebooks import get_recipe, plan_run
    from benchtop_lab.notebooks.recipes import display_command

    recipe = get_recipe("p4_act_vision")
    plan = plan_run(recipe, Path("outputs"), device="cuda", precision="fp16", dry_run=False)
    shown = _shell_commands((LESSON / "04-train-on-a-gpu.md").read_text(encoding="utf-8"))
    for name, argv in plan.compare_steps:
        assert shlex.split(display_command(argv)) in shown, f"chapter 4's {name} differs from the recipe"


def test_chapter_4_unzips_the_checkpoints_relative_to_the_project_folder() -> None:
    # Every command runs from the project folder (index), so a path that starts with projects/ would unzip
    # into outputs/projects/... where chapter 6's grade finds nothing (qa-lessons audit).
    page = (LESSON / "04-train-on-a-gpu.md").read_text(encoding="utf-8")
    assert "unzip checkpoints.zip -d outputs/" in page
    assert "-d projects/" not in page
    assert "variable `ROOT`" not in page  # ROOT is empty unless BENCHTOP_NOTEBOOK_ROOT is set
