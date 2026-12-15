# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Editorial checks shared by the project lessons: accessible figures and the house spelling and terms.

The rules are the ones in ``docs/contributing/writing-docs.md`` ("House style", "Figures", "Diagrams") and
ADR-069. Editorial pass 1 (S65) applies them to P0–P4; editorial pass 2 (S66) adds the remaining projects to
``EDITED``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EDITED = (
    "p0_setup",
    "p1_kinematics",
    "p2_demonstrations",
    "p3_first_policy",
    "p4_seeing_is_believing",
)
LESSONS = [ROOT / "projects" / name / "lesson" for name in EDITED]
PAGES = sorted(page for lesson in LESSONS for page in lesson.glob("*.md"))
FIGURE_FILES = sorted(
    path
    for lesson in LESSONS
    for path in lesson.rglob("*")
    if path.suffix in {".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"}
)

FENCE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>```|~~~)[^\n]*\n.*?^(?P=indent)(?P=fence)[ \t]*$", re.S | re.M
)
MERMAID = re.compile(r"^```mermaid[ \t]*\n(?P<body>.*?)^```[ \t]*$", re.S | re.M)
MD_IMAGE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)[^)]*\)")
HTML_IMG = re.compile(r"<img\b(?P<attrs>[^>]*)>", re.I)
FIGURE = re.compile(r"<figure\b.*?</figure>", re.S | re.I)
SNIPPET = re.compile(r'^--8<-- "(?P<path>[^"]+)"', re.M)
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
SHOWN_KEY = re.compile(r"^(?:title|description):")  # front-matter values the site renders
INLINE_CODE = re.compile(r"(`+)(?:(?!\n[ \t]*\n).)+?\1", re.S)  # never across a blank line
LINK_TARGET = re.compile(r"\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
HTML_TAG = re.compile(r"<[^>]+>")
HTML_CODE = re.compile(r"<code>.*?</code>", re.S)
MATHS = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$", re.S)
BLOCKQUOTE = re.compile(r"^[ \t]*>.*$", re.M)

MIN_ALT = 40
VAGUE_ALT = re.compile(r"^(image|picture|figure|screenshot|chart|plot|diagram)\b", re.I)

# Prose spellings that break the house style (ADR-069): the left-hand form, the form to use instead.
# Code, URLs, link targets, HTML attributes and quotations (blockquotes, such as a rubric prompt quoted word
# for word) are stripped first, so identifiers such as LeRobot's ``normalization_mapping`` or MuJoCo's
# ``modeling.html`` are untouched.
HOUSE_TERMS: dict[str, str] = {
    r"\b(?i:so[ _]?101)\b": "SO-101",
    r"\bSO-ARM101\b": "SO-101",
    r"\bLerobot\b": "LeRobot",
    r"\b(?:Mujoco|MuJoco)\b": "MuJoCo",
    r"\bFPS\b(?! and timestamps)": "fps (with a non-breaking space after the number, 30&nbsp;fps)",
    r"\btele-?op\b": "teleoperation (or the command name in code)",
    r"\btele-operat": "teleoperation",
    r"\bsuccess-rate\b": "success rate",
    r"\breport-card\b": "report card",
    r"\bdata sets?\b": "dataset",
    r"\bcheck-point\b": "checkpoint",
    # Any -ize word (normalize, optimizer, generalizes, rationalization…), except the -ize words British
    # spelling shares: size, seize, prize and their compounds (resize, downsize, oversized, capsize…).
    r"\b(?!(?i:(?:re|down|up|over|under|cap)?(?:siz|seiz|priz)))[A-Za-z]+iz"
    r"(?:e|es|ed|ing|ation|ations|er|ers|able|ably)\b": "British -ise",
    r"\bbehaviors?\b": "behaviour",
    r"\bcolors?\b": "colour",
    r"\bcent(?:er|ered|ers)\b": "centre",
    r"\bgray\b": "grey",
    r"\bmodeling\b": "modelling",
    r"\banalyz(?:e|es|ed|ing)\b": "analyse",
}


def _prose(text: str) -> str:
    """Markdown with code, maths, quotations, URLs, link targets and HTML tags blanked out, line for line."""

    def blank(match: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    def shown_front_matter(match: re.Match[str]) -> str:
        lines = match.group(0).split("\n")
        return "\n".join(
            SHOWN_KEY.sub(lambda key: " " * len(key.group(0)), line)
            if SHOWN_KEY.match(line)
            else " " * len(line)
            for line in lines
        )

    text = FRONT_MATTER.sub(shown_front_matter, text)
    for pattern in (
        FENCE,
        BLOCKQUOTE,
        INLINE_CODE,
        HTML_CODE,
        MATHS,
        LINK_TARGET,
        URL,
        HTML_TAG,
    ):
        text = pattern.sub(blank, text)
    return text


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_the_edited_projects_have_lessons() -> None:
    assert all(lesson.is_dir() for lesson in LESSONS)
    assert len(PAGES) >= 8 * len(EDITED)


@pytest.mark.parametrize("page", PAGES, ids=_rel)
def test_every_image_has_alt_text_that_states_the_finding(page: Path) -> None:
    text = FENCE.sub("", page.read_text(encoding="utf-8"))
    for match in MD_IMAGE.finditer(text):
        alt = match["alt"].strip()
        assert len(alt) >= MIN_ALT, f"{_rel(page)}: alt text of {match['src']} is too short: {alt!r}"
        assert not VAGUE_ALT.match(alt), f"{_rel(page)}: alt text of {match['src']} names the medium: {alt!r}"
        assert (page.parent / match["src"]).is_file(), f"{_rel(page)}: missing image {match['src']}"
    for match in HTML_IMG.finditer(text):
        alt = re.search(r'\balt="(?P<alt>[^"]*)"', match["attrs"])
        assert alt is not None, f"{_rel(page)}: <img> without alt text"
        assert len(alt["alt"].strip()) >= MIN_ALT, f"{_rel(page)}: <img> alt text is too short"


@pytest.mark.parametrize("page", PAGES, ids=_rel)
def test_every_figure_has_a_caption_and_an_accessible_name(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    for figure in FIGURE.finditer(text):
        block = figure.group(0)
        assert "<figcaption" in block, f"{_rel(page)}: figure without a caption:\n{block[:200]}"
        snippets = [ROOT / m["path"] for m in SNIPPET.finditer(block)]
        images = MD_IMAGE.findall(block) + HTML_IMG.findall(block)
        assert snippets or images, f"{_rel(page)}: figure with neither an image nor an inline chart"
        for svg in snippets:
            assert svg.is_file(), f"{_rel(page)}: inline chart {svg} is missing"
        if snippets:
            assert "aria-labelledby" in block or "aria-label" in block, (
                f"{_rel(page)}: the scrollable chart region needs a name (aria-labelledby the caption)"
            )


@pytest.mark.parametrize("figure", [p for p in FIGURE_FILES if p.suffix == ".svg"], ids=_rel)
def test_every_svg_figure_is_a_named_image(figure: Path) -> None:
    svg = figure.read_text(encoding="utf-8")
    root = re.search(r"<svg\b[^>]*>", svg)
    assert root is not None, f"{_rel(figure)} has no <svg> element"
    assert 'role="img"' in root.group(0), f'{_rel(figure)}: add role="img" to the <svg> element'
    title = re.search(r"<title[^>]*>(?P<title>.*?)</title>", svg, re.S)
    assert title is not None, f"{_rel(figure)}: the SVG needs a <title>"
    assert len(title["title"].strip()) >= 10, f"{_rel(figure)}: the SVG's <title> is too short to name it"


@pytest.mark.parametrize("figure", FIGURE_FILES, ids=_rel)
def test_every_figure_file_is_used_by_a_page(figure: Path) -> None:
    lesson = next(lesson for lesson in LESSONS if figure.is_relative_to(lesson))
    texts = "\n".join(page.read_text(encoding="utf-8") for page in lesson.glob("*.md"))
    assert re.search(rf"[/(\"]{re.escape(figure.name)}\b", texts), (
        f"{_rel(figure)} is not shown on any page of its lesson"
    )


@pytest.mark.parametrize("page", PAGES, ids=_rel)
def test_every_mermaid_diagram_has_an_accessible_title_and_description(page: Path) -> None:
    for diagram in MERMAID.finditer(page.read_text(encoding="utf-8")):
        body = diagram["body"]
        assert re.search(r"^\s*accTitle:\s*\S", body, re.M), f"{_rel(page)}: mermaid diagram without accTitle"
        assert re.search(r"^\s*accDescr(?::\s*\S|\s*\{)", body, re.M), (
            f"{_rel(page)}: mermaid diagram without accDescr"
        )


@pytest.mark.parametrize("page", PAGES, ids=_rel)
def test_prose_follows_the_house_spelling_and_terms(page: Path) -> None:
    lines = _prose(page.read_text(encoding="utf-8")).splitlines()
    problems = [
        f"{_rel(page)}:{number}: {match.group(0)!r} -> {preferred}"
        for number, line in enumerate(lines, start=1)
        for pattern, preferred in HOUSE_TERMS.items()
        for match in re.finditer(pattern, line)
    ]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("figure", [p for p in FIGURE_FILES if p.suffix == ".svg"], ids=_rel)
def test_svg_titles_and_descriptions_follow_the_house_spelling_and_terms(figure: Path) -> None:
    svg = figure.read_text(encoding="utf-8")
    spoken = " ".join(re.findall(r"<(?:title|desc)[^>]*>(.*?)</(?:title|desc)>", svg, re.S))
    problems = [
        f"{_rel(figure)}: {match.group(0)!r} -> {preferred}"
        for pattern, preferred in HOUSE_TERMS.items()
        for match in re.finditer(pattern, spoken)
    ]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("Train it on the SO101 arm.", True),
        ("Install Lerobot first.", True),
        ("The target FPS is 30.", True),
        ("The inputs are normalized.", True),
        ("Its behavior changes.", True),
        ("The MLP generalizes to new seeds.", True),
        ("Resize the image to the batch size.", False),
        ("Do not emphasize it.", True),
        ("The data were synthesized.", True),
        ("A customizable recipe.", True),
        ("Capsized, downsized and oversized prizes.", False),
        ("Two data sets.", True),
        ("Drive the so101 arm.", True),
        ("    ```python\n    normalized = x\n    ```", False),
        ("A stray ` backtick.\n\nThe inputs are normalized.", True),
        ("---\ntitle: Normalized inputs\nhide: [toc]\n---\n", True),
        ("---\ntitle: Inputs\nsearch_boost: normalized\n---\n", False),
        ("Run `lerobot-record --robot.type=so101_follower`.", False),
        ("See [the guide](https://mujoco.readthedocs.io/en/stable/modeling.html).", False),
        ("LeRobot's `normalization_mapping` normalises the state.", False),
        ("Use teleoperation to record.", False),
        ("```python\nnormalized = x  # Mujoco\n```", False),
        ('<span class="center">The SO-101 at 30&nbsp;fps.</span>', False),
        ("<dd><code>outputs/reach-teleop/</code></dd>", False),
        ("The doctor's D2 FPS and timestamps check.", False),
        ("> Name one cause (the data or the input normalization).", False),
    ],
)
def test_the_house_terms_check_flags_prose_and_spares_code(text: str, flagged: bool) -> None:
    prose = _prose(text)
    found = any(re.search(pattern, prose) for pattern in HOUSE_TERMS)
    assert found is flagged
