# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's lesson figures: drawn from the model and the evidence, accessible, and shown on their pages."""

from __future__ import annotations

import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

PROJECT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT / "lesson" / "figures"
SVG = "{http://www.w3.org/2000/svg}"
PAGES = {
    "chain-side-view.svg": "01-frames-and-the-chain.md",
    "noise-sweep.svg": "07-when-the-expert-breaks.md",
}


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)  # noqa: S314 (our own output, not untrusted data)


@pytest.fixture(scope="module")
def figures() -> ModuleType:
    spec = importlib.util.spec_from_file_location("p1_make_figures", PROJECT / "tools" / "make_figures.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is created
    spec.loader.exec_module(module)
    return module


def test_every_figure_file_is_generated_and_every_generated_figure_is_committed(figures: ModuleType) -> None:
    assert set(figures.FIGURE_FILES) == {p.name for p in FIGURES.glob("*.svg")} == set(PAGES)


@pytest.mark.parametrize("name", sorted(PAGES))
def test_the_committed_figure_is_byte_identical_to_a_fresh_drawing(figures: ModuleType, name: str) -> None:
    fresh = figures.FIGURE_FILES[name]()
    assert (FIGURES / name).read_text(encoding="utf-8") == fresh, (
        f"{name} is stale: run `uv run python projects/p1_kinematics/tools/make_figures.py`"
    )


@pytest.mark.parametrize("name", sorted(PAGES))
def test_the_figure_is_an_accessible_self_contained_svg_with_a_dark_variant(name: str) -> None:
    text = (FIGURES / name).read_text(encoding="utf-8")
    root = _parse(text)
    assert root.get("role") == "img"
    labelled = (root.get("aria-labelledby") or "").split()
    ids = {el.get("id") for el in root.iter() if el.get("id")}
    assert len(labelled) == 2
    assert set(labelled) <= ids
    assert (root.findtext(f"{SVG}title") or "").strip()
    assert len((root.findtext(f"{SVG}desc") or "").split()) >= 30
    assert "prefers-color-scheme: dark" in text
    assert not re.search(r"(?:href|src)=\"(?:https?:)?//", text), "a figure must not load anything remote"
    assert "<script" not in text


@pytest.mark.parametrize("name", sorted(PAGES))
def test_the_figure_is_shown_on_its_page_with_alt_text_and_a_caption(name: str) -> None:
    page = (PROJECT / "lesson" / PAGES[name]).read_text(encoding="utf-8")
    match = re.search(
        r"<figure markdown class=\"scroll-figure\">\s*!\[(?P<alt>[^\]]+)\]\(figures/"
        + re.escape(name)
        + r"\)",
        page,
    )
    assert match is not None, f"{PAGES[name]} does not show figures/{name} in a figure"
    assert len(match["alt"].split()) >= 12
    tail = page[match.end() :]
    assert tail.index("<figcaption>") < tail.index("</figure>")


def test_the_sweep_shows_every_recorded_suite_with_its_interval(figures: ModuleType) -> None:
    rows = figures.sweep_rows()
    assert [(r.group, r.successes) for r in rows] == [
        ("nominal", 100),
        ("action noise", 93),
        ("action noise", 84),
        ("action noise", 48),
        ("latency", 100),
        ("latency", 100),
        ("latency", 100),
    ]
    assert all(0 <= r.low <= r.successes / r.episodes <= r.high <= 1 for r in rows)
    text = (FIGURES / "noise-sweep.svg").read_text(encoding="utf-8")
    assert "48/100 · 0.48 [0.38, 0.58]" in text
    # Series differ by marker shape as well as colour: circle, diamond (polygon), square (rect).
    assert text.count('<circle class="k"') == 1
    assert text.count('<polygon class="v"') == 3
    assert text.count('<rect class="b"') == 3


def test_the_chain_figure_is_drawn_from_the_model_at_the_home_pose(figures: ModuleType) -> None:
    from benchtop_sim.so101 import HOME

    assert tuple(figures.HOME_DEG) == tuple(HOME[:5])
    points = figures.chain_points()
    # Chapter 1's table: the shoulder sits 38.8 mm forward and 62.4 mm up from the base, whatever the pose.
    assert points["shoulder_pan"] * 1000 == pytest.approx([38.8, 0.0, 62.4], abs=0.05)
    assert points["tcp"][0] > points["wrist_roll"][0] > 0  # at home the gripper reaches forward
    desc = _parse((FIGURES / "chain-side-view.svg").read_text(encoding="utf-8")).findtext(f"{SVG}desc")
    assert desc is not None
    assert f"TCP ({round(1000 * points['tcp'][0])}, {round(1000 * points['tcp'][2])})" in desc
