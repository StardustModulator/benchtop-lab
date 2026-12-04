# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The mat measured from its SVG: page size, grid, zones, base, markers, ruler and the two-sheet split.

One SVG user unit is one millimetre (`width="297mm"` with `viewBox="0 0 297 420"`), so every number read
here is a physical distance on the printed sheet.
"""

from __future__ import annotations

import itertools
import math
import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

import pytest

from benchtop_real.evaluation import MAT_ID, ZONE_IDS
from benchtop_real.mat import PAPERS, Paper, paper, render_svg, sheets, zone_spots
from benchtop_real.mat.canvas import CANVAS_HEIGHT, CANVAS_WIDTH
from benchtop_real.mat.geometry import (
    BASE_FRONT_MM,
    BASE_HALF_WIDTH_MM,
    CUBE_MM,
    FIDUCIAL_MM,
    GRID_MM,
    GRID_NEAR_MM,
    RULER_MM,
    TOUCH_POINTS,
    ZONE_MM,
)
from benchtop_real.mat.layout import OVERLAP_MM, SEAM_Y

if TYPE_CHECKING:
    from collections.abc import Iterator

NS = {"svg": "http://www.w3.org/2000/svg"}
_TRANSLATE = re.compile(r"translate\(([-\d.]+) ([-\d.]+)\)")


SHEETS = [(p.key, index) for p in PAPERS for index in range(p.tiles)]
"""Every sheet of every paper: each draws the whole canvas (clipped), so each can be measured."""
_SHEET_IDS = [f"{key}-{index + 1}" for key, index in SHEETS]


def _svg(key: str, sheet: int = 0) -> ET.Element:
    return ET.fromstring(render_svg(sheets(paper(key))[sheet]).encode())  # noqa: S314  (our own output)


def _group(root: ET.Element, ident: str) -> ET.Element:
    found = root.find(f".//svg:g[@id='{ident}']", NS)
    assert found is not None, ident
    return found


def _lines(element: ET.Element) -> Iterator[tuple[float, float, float, float]]:
    for line in element.iterfind(".//svg:line", NS):
        yield tuple(float(line.get(k, "nan")) for k in ("x1", "y1", "x2", "y2"))  # type: ignore[misc]


def _rects(element: ET.Element) -> list[tuple[float, float, float, float]]:
    return [
        tuple(float(rect.get(k, "nan")) for k in ("x", "y", "width", "height"))  # type: ignore[misc]
        for rect in element.iterfind(".//svg:rect", NS)
    ]


def _cross_centre(group: ET.Element) -> tuple[float, float]:
    """Centre of a zone's cross: the midpoint of its one horizontal 14 mm line."""
    ((x1, y1, x2, _y2),) = [ln for ln in _lines(group) if ln[1] == ln[3] and math.isclose(ln[2] - ln[0], 14)]
    return (x1 + x2) / 2, y1


@pytest.mark.parametrize("target", PAPERS, ids=lambda p: p.key)
def test_page_is_the_paper_size_in_millimetres(target: Paper) -> None:
    for page in sheets(target):
        root = ET.fromstring(render_svg(page).encode())  # noqa: S314  (our own output)
        width, height = page.width, page.height
        assert root.get("width") == f"{width:g}mm"
        assert root.get("height") == f"{height:g}mm"
        assert root.get("viewBox") == f"0 0 {width:g} {height:g}"
        assert root.get("data-mat") == MAT_ID
        assert root.find("svg:title", NS) is not None
        assert root.find("svg:desc", NS) is not None


def test_paper_sizes_are_the_standard_ones() -> None:
    sizes = {p.key: (p.width, p.height, p.tiles) for p in PAPERS}
    assert sizes == {
        "a3": (297.0, 420.0, 1),
        "tabloid": (279.4, 431.8, 1),
        "a4": (297.0, 210.0, 2),  # landscape
        "letter": (279.4, 215.9, 2),  # landscape
    }


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_grid_is_180_mm_square_and_zones_are_60_mm_apart(sheet: tuple[str, int]) -> None:
    root = _svg(*sheet)
    ((x, y, width, height),) = _rects(_group(root, "grid"))
    assert (width, height) == (GRID_MM, GRID_MM) == (180.0, 180.0)
    centres = {zone_id: _cross_centre(_group(root, f"zone-{zone_id}")) for zone_id in ZONE_IDS}
    assert set(centres) == set(ZONE_IDS)
    # Row A at the bottom of the sheet (largest y), column 1 on the left (smallest x).
    for row in "ABC":
        xs = [centres[f"{row}{c}"][0] for c in "123"]
        assert [b - a for a, b in itertools_pairs(xs)] == [ZONE_MM, ZONE_MM]
    for column in "123":
        ys = [centres[f"{r}{column}"][1] for r in "ABC"]
        assert [a - b for a, b in itertools_pairs(ys)] == [ZONE_MM, ZONE_MM]
    # The grid outline is centred on the zones: A1's centre is half a zone in from the bottom-left corner.
    assert centres["A1"] == (x + ZONE_MM / 2, y + GRID_MM - ZONE_MM / 2)


def itertools_pairs(values: list[float]) -> list[tuple[float, float]]:
    return list(itertools.pairwise(values))


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_zone_groups_carry_their_base_frame_position(sheet: tuple[str, int]) -> None:
    root = _svg(*sheet)
    for spot in zone_spots():
        group = _group(root, f"zone-{spot.id}")
        assert group.get("data-zone") == spot.id
        assert float(group.get("data-x-mm", "nan")) == spot.x_mm
        assert float(group.get("data-y-mm", "nan")) == spot.y_mm
        texts = [t.text for t in group.iterfind(".//svg:text", NS)]
        assert spot.id in texts


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_cube_outline_ticks_mark_a_30_mm_square_round_each_cross(sheet: tuple[str, int]) -> None:
    root = _svg(*sheet)
    group = _group(root, "zone-B2")
    cx, cy = _cross_centre(group)
    corners = {(x1, y1) for x1, y1, x2, y2 in _lines(group) if math.isclose(math.dist((x1, y1), (x2, y2)), 4)}
    half = CUBE_MM / 2
    assert corners == {(cx + sx * half, cy + sy * half) for sx in (-1, 1) for sy in (-1, 1)}


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_base_front_edge_is_the_measured_distance_from_row_a(sheet: tuple[str, int]) -> None:
    root = _svg(*sheet)
    base = _group(root, "base")
    front = next(ln for ln in _lines(base) if ln[1] == ln[3])
    assert math.isclose(front[2] - front[0], 2 * BASE_HALF_WIDTH_MM)
    a2 = _cross_centre(_group(root, "zone-A2"))
    assert math.isclose(front[1] - a2[1], zone_spots()[1].x_mm - BASE_FRONT_MM)
    assert math.isclose((front[0] + front[2]) / 2, a2[0])  # base centred on the middle column
    ((gx, gy, _gw, gh),) = _rects(_group(root, "grid"))
    assert math.isclose(front[1] - (gy + gh), GRID_NEAR_MM - BASE_FRONT_MM)
    assert gx < front[0]


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_fiducials_are_24_mm_markers_of_4_mm_cells(sheet: tuple[str, int]) -> None:
    root = _svg(*sheet)
    for marker in range(4):
        rects = _rects(_group(root, f"fiducial-{marker}"))
        left = min(r[0] for r in rects)
        top = min(r[1] for r in rects)
        right = max(r[0] + r[2] for r in rects)
        bottom = max(r[1] + r[3] for r in rects)
        assert (right - left, bottom - top) == pytest.approx((FIDUCIAL_MM, FIDUCIAL_MM))
        assert all(math.isclose(r[3], FIDUCIAL_MM / 6) for r in rects)


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_touch_points_ring_the_grid_intersections(sheet: tuple[str, int]) -> None:
    root = _svg(*sheet)
    ((gx, gy, _gw, gh),) = _rects(_group(root, "grid"))
    for point in TOUCH_POINTS:
        circle = _group(root, f"touch-{point.id}").find("svg:circle", NS)
        assert circle is not None
        cx, cy = float(circle.get("cx", "nan")), float(circle.get("cy", "nan"))
        # Back to the base frame: x forward from the grid's near edge, y to the left of the centre line.
        assert math.isclose(GRID_NEAR_MM + (gy + gh - cy), point.x_mm)
        assert math.isclose((gx + GRID_MM / 2) - cx, point.y_mm)


@pytest.mark.parametrize("sheet", SHEETS, ids=_SHEET_IDS)
def test_ruler_is_100_mm_with_a_tick_every_10_mm(sheet: tuple[str, int]) -> None:
    ruler = _group(_svg(*sheet), "ruler")
    assert ruler.get("data-length-mm") == "100"
    (rule,) = [ln for ln in _lines(ruler) if ln[0] == ln[2]]
    assert rule[3] - rule[1] == RULER_MM
    ticks = sorted(ln[1] for ln in _lines(ruler) if ln[1] == ln[3])
    assert ticks == [rule[1] + 10 * k for k in range(11)]


def test_ruler_is_printed_whole_on_one_sheet_and_clear_of_the_base() -> None:
    """A ruler cut by the seam or hidden under the arm's base could not check the print."""
    rule = next(ln for ln in _lines(_group(_svg("a3"), "ruler")) if ln[0] == ln[2])
    assert rule[3] < SEAM_Y - OVERLAP_MM / 2  # all of it above sheet 2's band, so whole on sheet 1
    (front,) = [ln for ln in _lines(_group(_svg("a3"), "base")) if ln[1] == ln[3]]
    assert rule[0] < front[0]  # left of the base plate
    assert rule[3] < front[1]  # and above its front edge


def test_printed_text_has_no_leading_or_doubled_spaces() -> None:
    """SVG collapses runs of spaces, so indentation must come from positions, not spaces."""
    for key, index in SHEETS:
        for text in _svg(key, index).iterfind(".//svg:text", NS):
            content = text.text or ""
            assert content == content.strip(), content
            assert "  " not in content, content


def test_printed_text_is_at_least_7_pt() -> None:
    """Labels at least 2.5 mm (about 7 pt): the mat is read at arm's length."""
    for text in _svg("a4", 0).iterfind(".//svg:text", NS):
        assert float(text.get("font-size", "0")) >= 2.5, text.text


@pytest.mark.parametrize("key", ["a3", "tabloid"])
def test_single_sheet_centres_the_whole_canvas(key: str) -> None:
    target = paper(key)
    root = _svg(key)
    view = root.find("svg:g", NS)
    assert view is not None
    match = _TRANSLATE.fullmatch(view.get("transform", ""))
    assert match is not None
    dx, dy = float(match[1]), float(match[2])
    assert math.isclose(dx, (target.width - CANVAS_WIDTH) / 2)
    assert math.isclose(dy, (target.height - CANVAS_HEIGHT) / 2)
    assert min(dx, dy) >= target.margin


@pytest.mark.parametrize("key", ["a4", "letter"])
def test_two_sheets_overlap_by_12_mm_round_the_seam_and_cover_the_canvas(key: str) -> None:
    target = paper(key)
    pages = sheets(target)
    assert [(p.number, p.count) for p in pages] == [(1, 2), (2, 2)]
    clips = []
    for index in range(2):
        root = _svg(key, index)
        clip_path = root.find(".//svg:clipPath", NS)
        view = root.find("svg:g", NS)
        assert clip_path is not None
        assert view is not None
        (clip,) = _rects(clip_path)
        clips.append(clip)
        match = _TRANSLATE.fullmatch(view.get("transform", ""))
        assert match is not None
        top_on_page = clip[1] + float(match[2])
        assert top_on_page >= target.margin - 1e-9
        assert top_on_page + clip[3] <= target.height - target.margin + 1e-9
        # Registration crosses on both sheets, at the seam.
        seam_marks = [ln for ln in _lines(root) if ln[1] == ln[3] == SEAM_Y and ln[2] - ln[0] == 8]
        assert len(seam_marks) == 2
        dashed = [
            line
            for line in root.iterfind(".//svg:line", NS)
            if line.get("stroke-dasharray") and line.get("y1") == f"{SEAM_Y:g}"
        ]
        assert len(dashed) == (1 if index == 0 else 0)  # only sheet 1 has the cut line
    (x1, top1, w1, h1), (x2, top2, w2, h2) = clips
    assert (x1, w1, x2, w2) == (0, CANVAS_WIDTH, 0, CANVAS_WIDTH)
    assert top1 == 0
    assert top2 + h2 == CANVAS_HEIGHT
    assert top1 + h1 - top2 == OVERLAP_MM
    assert top2 < SEAM_Y < top1 + h1


def test_text_is_escaped_and_svg_parses() -> None:
    svg = render_svg(sheets(paper("a3"))[0])
    assert svg.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!-- SPDX-FileCopyrightText')
    assert "CC-BY-4.0" in svg
    assert "<script" not in svg
    assert "http://" not in svg.replace("http://www.w3.org/2000/svg", "")
