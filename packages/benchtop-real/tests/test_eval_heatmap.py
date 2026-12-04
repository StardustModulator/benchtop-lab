# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The zone heatmap: a snapshot of the worked example, readable ink on every fill, and honest labels.

Regenerate the snapshot after an intended change to the figure (and look at it in light and dark):

```bash
BENCHTOP_UPDATE_SNAPSHOTS=1 uv run pytest packages/benchtop-real/tests/test_eval_heatmap.py
```
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from real_eval_examples import entry, example_log

from benchtop_real.evaluation import zone_heatmap
from benchtop_real.evaluation.heatmap import CIVIDIS, contrast, fill_for, ink_for

SNAPSHOT = Path(__file__).parent / "snapshots" / "zone-heatmap.svg"
DOCS = Path(__file__).resolve().parents[3] / "docs"
DOCS_COPY = DOCS / "reference" / "assets" / "real-eval-zone-heatmap.svg"
_SVG = "{http://www.w3.org/2000/svg}"


def test_heatmap_matches_the_snapshot() -> None:
    svg = zone_heatmap(example_log())
    if os.environ.get("BENCHTOP_UPDATE_SNAPSHOTS"):
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(svg, encoding="utf-8")
        DOCS_COPY.write_text(svg, encoding="utf-8")
    assert svg == SNAPSHOT.read_text(encoding="utf-8"), "figure changed: see this module's docstring"
    assert DOCS_COPY.read_text(encoding="utf-8") == svg, "the docs show the snapshot"


def test_the_svg_is_well_formed_and_described() -> None:
    root = ET.fromstring(zone_heatmap(example_log()))  # noqa: S314  (our own output)
    assert root.get("role") == "img"
    title = root.find(f"{_SVG}title")
    desc = root.find(f"{_SVG}desc")
    assert title is not None
    assert desc is not None
    assert title.text == "Success by zone of the grid mat"
    text = desc.text or ""
    assert "15 of 20 trials succeeded" in text
    for zone_id in ("A1", "B2", "C3"):
        assert zone_id in text
    assert "C3 far right: 0 of 2 succeeded" in text
    assert "robot base at the bottom" in text


def test_every_cell_shows_its_count_so_colour_is_not_the_only_cue() -> None:
    svg = zone_heatmap(example_log())
    counts = re.findall(r'class="count"[^>]*>(\d+/\d+)<', svg)
    assert sorted(counts) == sorted(["1/2", "2/2", "2/2", "1/2", "2/2", "3/3", "2/3", "2/2", "0/2"])


def test_zones_without_trials_are_hatched_and_say_so() -> None:
    partial = example_log([entry("success"), None])
    svg = zone_heatmap(partial)
    assert svg.count(">not tested</text>") == 8 + 1, "eight cells and the legend"
    assert svg.count('class="count"') == 1
    assert "1 of 1 trials succeeded (of 20 planned)" in svg
    empty = zone_heatmap(example_log([None]))
    assert "No trials yet." in empty
    assert empty.count(">not tested</text>") == 9 + 1


def test_rows_put_the_robot_at_the_bottom() -> None:
    svg = zone_heatmap(example_log())

    def y_of(zone_id: str) -> int:
        match = re.search(rf'y="(\d+)">{zone_id}</text>', svg)
        assert match is not None
        return int(match.group(1))

    def x_of(zone_id: str) -> int:
        match = re.search(rf'x="(\d+)" y="\d+">{zone_id}</text>', svg)
        assert match is not None
        return int(match.group(1))

    assert y_of("A1") > y_of("B1") > y_of("C1"), "row A (near) is lowest"
    assert x_of("A1") < x_of("A2") < x_of("A3"), "column 1 (robot's left) is leftmost"
    base = re.search(r'y="(\d+)" text-anchor="middle">Robot base', svg)
    assert base is not None
    assert int(base.group(1)) > y_of("A1")


@pytest.mark.parametrize("rate", [k / 200 for k in range(201)])
def test_count_ink_is_readable_on_every_fill(rate: float) -> None:
    fill = fill_for(rate)
    assert contrast(fill, ink_for(fill)) >= 3.8, "large text needs 3:1 (WCAG 1.4.3); keep a margin"


def test_the_scale_runs_light_to_dark_through_the_anchors() -> None:
    assert fill_for(0.0) == CIVIDIS[0]
    assert fill_for(1.0) == CIVIDIS[-1]
    assert fill_for(0.5) == CIVIDIS[2]
    assert fill_for(-1) == CIVIDIS[0]
    assert fill_for(2) == CIVIDIS[-1]
    assert contrast("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert contrast("#1F1F1F", "#1F1F1F") == pytest.approx(1.0)
