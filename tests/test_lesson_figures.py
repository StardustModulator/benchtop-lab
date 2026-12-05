# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The lesson figures are drawn from the committed records, kept up to date, accessible and theme-neutral."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import lesson_figures as lf

ROOT = Path(__file__).resolve().parent.parent
SVG = "{http://www.w3.org/2000/svg}"


def test_committed_figures_match_the_records() -> None:
    assert lf.stale() == [], "Run `uv run python tools/lesson_figures.py`."
    assert lf.main(["--check"]) == 0


@pytest.mark.parametrize("path", sorted(lf.figures()), ids=lambda path: path.name)
def test_every_figure_is_an_accessible_theme_neutral_svg(path: Path) -> None:
    svg = lf.figures()[path]
    root = ET.fromstring(svg.replace("<svg ", f'<svg xmlns="{SVG[1:-1]}" ', 1))  # noqa: S314 (our own output)
    assert root.get("role") == "img"
    labelled = (root.get("aria-labelledby") or "").split()
    ids = {element.get("id"): element for element in root.iter() if element.get("id")}
    assert [ids[i].tag for i in labelled] == [f"{SVG}title", f"{SVG}desc"]
    assert len(ids[labelled[1]].text or "") > 80, "the description states the finding"
    # No colours of their own: the site's style sheet colours every mark from the tokens.
    assert not re.search(r"#[0-9A-Fa-f]{3,6}\b|\b(fill|stroke|style)=", svg)
    assert "<script" not in svg
    assert "href" not in svg


@pytest.mark.parametrize("path", sorted(lf.figures()), ids=lambda path: path.name)
def test_every_figure_is_inlined_by_a_lesson_page_with_a_caption(path: Path) -> None:
    snippet = f'--8<-- "{path.relative_to(ROOT).as_posix()}"'
    pages = [page for page in (ROOT / "projects").glob("*/lesson/*.md") if snippet in page.read_text("utf-8")]
    assert len(pages) == 1, (snippet, pages)
    text = pages[0].read_text(encoding="utf-8")
    block = text[text.index(snippet) - 200 : text.index(snippet) + 900]
    assert '<figure class="chart-figure">' in block
    # A focusable scroll region needs a role and a name: the figure's caption.
    caption = f"fig-{pages[0].parent.parent.name.split('_')[0]}-{path.stem}"
    assert f'<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="{caption}">' in block
    assert f'<figcaption id="{caption}">' in block
    assert "Data:" in block


def test_the_exam_figure_states_the_recorded_numbers() -> None:
    desc = re.search(r"<desc[^>]*>(.*?)</desc>", lf.exam_figure())
    assert desc is not None
    assert "54, 56, 59 times" in desc.group(1)
    assert "ACT, trained once, 26 times" in desc.group(1)
    assert "26/100 · 0.26 [0.18, 0.35]" in lf.exam_figure()
    assert lf.exam_figure().count('class="threshold level-pass"') == 4 + 1  # four rows and the legend


def test_the_demonstrations_figure_states_the_recorded_numbers() -> None:
    svg = lf.demonstrations_figure()
    for text in ("19/100 · 0.19 [0.13, 0.28]", "35/100 · 0.35 [0.26, 0.45]", "54/100 · 0.54 [0.44, 0.63]"):
        assert text in svg
    assert "400 with --noise 1.0" in svg


def test_the_loss_figure_plots_every_logged_step_inside_the_axes() -> None:
    svg = lf.loss_figure()
    path = re.search(r'<path class="line s0" d="M([^"]+)"', svg)
    assert path is not None
    points = [tuple(map(float, point.split())) for point in path.group(1).split("L")]
    assert len(points) == 200
    assert all(64 <= x <= lf.LOSS_WIDTH - 24 and 36 <= y <= lf.LOSS_HEIGHT - 52 for x, y in points)
    assert "0.255 after 100 steps" in svg
    assert "0.015 after 20,000" in svg


def test_check_reports_a_stale_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lf, "P3_FIGURES", tmp_path)
    monkeypatch.setattr(lf, "ROOT", tmp_path.parent)
    assert lf.main(["--check"]) == 1
    assert lf.main([]) == 0
    assert lf.stale() == []
    (tmp_path / "exam.svg").write_text("<svg/>\n", encoding="utf-8")
    assert lf.stale() == [tmp_path / "exam.svg"]
