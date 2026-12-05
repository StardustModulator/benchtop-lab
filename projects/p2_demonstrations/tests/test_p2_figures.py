# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P2 lesson's figures are drawn from the record and the data, accessible, themed and embedded."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import pytest

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "projects" / "p2_demonstrations" / "lesson" / "assets"
SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def figures_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("p2_figures", ROOT / "tools" / "p2_figures.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["p2_figures"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def drawn(figures_module: ModuleType) -> dict[str, str]:
    figures: dict[str, str] = figures_module.figures()
    return figures


def test_the_committed_figures_are_what_the_tool_draws(drawn: dict[str, str]) -> None:
    assert sorted(drawn) == sorted(p.name for p in ASSETS.glob("*.svg"))
    for name, svg in drawn.items():
        assert (ASSETS / name).read_text(encoding="utf-8") == svg, (
            f"run uv run python tools/p2_figures.py ({name})"
        )


@pytest.mark.parametrize("name", ["coverage.svg", "averaging.svg"])
def test_each_figure_has_a_title_a_description_and_a_dark_theme(name: str) -> None:
    text = (ASSETS / name).read_text(encoding="utf-8")
    root = ET.fromstring(text)  # noqa: S314 - the repository's own file
    assert root.get("role") == "img"
    title, desc = root.find(f"{SVG}title"), root.find(f"{SVG}desc")
    assert title is not None
    assert desc is not None
    assert (title.text or "").strip()
    assert len((desc.text or "").split()) >= 20
    assert "@media (prefers-color-scheme: dark)" in text
    assert "http://" not in text.replace("http://www.w3.org/2000/svg", "")
    assert len(text.encode()) < 300_000


def test_the_coverage_figure_shows_the_records_counts(drawn: dict[str, str]) -> None:
    desc = re.search(r"<desc[^>]*>(.*)</desc>", drawn["coverage.svg"], re.S)
    assert desc is not None
    for n, cells in (("3", 2), ("25", 8), ("100", 9)):
        assert f"The first {n} episodes start in {cells} of 9 cells." in desc.group(1)
    assert drawn["coverage.svg"].count('class="dot"') == 3 + 25 + 100
    assert drawn["coverage.svg"].count('class="empty"') == 7 + 1 + 0


def test_the_records_starts_bin_to_its_counts_and_the_figure_is_not_mirrored(drawn: dict[str, str]) -> None:
    """The dots and the counts agree with D11's grid; column 0 (yaw −45°, the arm's right) is drawn right."""
    import json

    import numpy as np

    from benchtop_data.config import DoctorConfig
    from benchtop_data.coverage import Sector, grid_coverage

    record = json.loads((ROOT / "projects/p2_demonstrations/reference/runs.json").read_text(encoding="utf-8"))
    expert = record["expert"]
    area = Sector(
        kind="sector", radius=tuple(expert["area"]["radius"]), yaw_deg=tuple(expert["area"]["yaw_deg"])
    )
    starts = np.asarray(expert["cube_starts"], dtype=np.float64)
    for n in ("3", "25", "100"):
        grid = grid_coverage(starts[: int(n)], area, rows=3, cols=3, margin=DoctorConfig().coverage.margin_m)
        assert grid.counts.tolist() == expert["coverage"][n]["counts"], n
    labels = re.findall(r'<text class="count" x="([\d.]+)" y="([\d.]+)"', drawn["coverage.svg"])[:9]
    xs = [float(x) for x, _ in labels]
    assert xs[0] > xs[1] > xs[2]  # row 0, columns 0..2 run right to left


def test_the_averaging_figure_draws_every_episode_and_both_summaries(drawn: dict[str, str]) -> None:
    svg = drawn["averaging.svg"]
    assert svg.count('<polyline class="thin usual"') == 15
    assert svg.count('<polyline class="thin other"') == 5
    assert svg.count('<polyline class="bold ink"') == 1
    assert svg.count('<polyline class="bold ink dash"') == 1


def test_the_lesson_and_the_primer_embed_the_figures_with_alt_text_and_captions() -> None:
    chapter = (ROOT / "projects/p2_demonstrations/lesson/04-coverage-and-consistency.md").read_text(
        encoding="utf-8"
    )
    primer = (ROOT / "docs/concepts/averaging-demonstrations.md").read_text(encoding="utf-8")
    for page, names in ((chapter, ("coverage.svg", "averaging.svg")), (primer, ("averaging.svg",))):
        for name in names:
            match = re.search(
                rf"<figure markdown>\s*!\[([^\]]{{40,}})\]\([^)]*{name}\).*?<figcaption>", page, re.S
            )
            assert match is not None, name
