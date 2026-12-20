# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The PDF renderer: page sizes, structure, the printed grid size, reproducibility and refusals."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import pytest

from benchtop_real.mat import PAPERS, Paper, paper, render_pdf, sheets
from benchtop_real.mat.drawing import COLOURS, Box, Circle, Group, Item, Line, Rect, Sheet, Text, View
from benchtop_real.mat.geometry import GRID_MM
from benchtop_real.mat.pdf import PT_PER_MM

_OBJ = re.compile(rb"(\d+) 0 obj\n")


def _pdf(key: str) -> bytes:
    pages = sheets(paper(key))
    return render_pdf(pages, title=pages[0].title)


def _streams(pdf: bytes) -> list[bytes]:
    out = []
    for match in re.finditer(rb"/Length (\d+) /Filter /FlateDecode >>\nstream\n", pdf):
        start = match.end()
        out.append(zlib.decompress(pdf[start : start + int(match[1])]))
    return out


@pytest.mark.parametrize("target", PAPERS, ids=lambda p: p.key)
def test_one_page_per_sheet_at_the_paper_size(target: Paper) -> None:
    key = target.key
    pdf = _pdf(key)
    boxes = re.findall(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", pdf)
    assert len(boxes) == target.tiles
    for width, height in boxes:
        assert float(width) == pytest.approx(target.width * PT_PER_MM, abs=0.001)
        assert float(height) == pytest.approx(target.height * PT_PER_MM, abs=0.001)
    assert f"/Count {target.tiles}".encode() in pdf


def test_structure_is_a_valid_pdf_with_a_correct_cross_reference_table() -> None:
    pdf = _pdf("a4")
    assert pdf.startswith(b"%PDF-1.7\n")
    assert pdf.endswith(b"%%EOF\n")
    startxref = int(re.findall(rb"startxref\n(\d+)\n", pdf)[-1])
    assert pdf[startxref:].startswith(b"xref\n0 ")
    entries = re.findall(rb"(\d{10}) 00000 n \n", pdf[startxref:])
    for number, offset in enumerate(entries, start=1):
        match = _OBJ.match(pdf, int(offset))
        assert match is not None
        assert int(match[1]) == number
    assert b"/PrintScaling /None" in pdf  # viewers print at 100 % by default
    assert b"/CreationDate" not in pdf


def test_rendering_is_byte_for_byte_reproducible() -> None:
    assert _pdf("letter") == _pdf("letter")


def test_grid_is_drawn_180_mm_square() -> None:
    side = f"{GRID_MM * PT_PER_MM:.3f}".rstrip("0").encode()
    (content,) = _streams(_pdf("a3"))
    assert re.search(rb" " + re.escape(side) + rb" " + re.escape(side) + rb" re\nS", content)
    assert b"/F4 " in content
    assert b"(A1) Tj" in content
    assert b"(C3) Tj" in content


def test_every_page_draws_inside_a_clip_and_names_its_fonts() -> None:
    pdf = _pdf("a4")
    streams = _streams(pdf)
    assert len(streams) == 2
    for content in streams:
        assert b" re W n" in content
        assert content.count(b"q ") == content.count(b"\nQ")
    for name in (b"Helvetica", b"Helvetica-Bold", b"Times-Roman", b"Courier", b"Courier-Bold"):
        assert b"/BaseFont /" + name + b" " in pdf


def _one(*items: Item) -> bytes:
    sheet = Sheet(100, 100, items, "t", "d")
    (content,) = _streams(render_pdf([sheet], title="test"))
    return content


def test_primitives_convert_to_points_with_y_up() -> None:
    content = _one(Line(0, 0, 25.4, 0, width=0.254, dash=(2.54,)))
    assert b"0 283.465 m 72 283.465 l S" in content
    assert b"0.047 0.133 0.176 RG 0.72 w [7.2] 0 d" in content  # the ink token #0C222D
    content = _one(Rect(Box(0, 0, 25.4, 25.4), fill="marker"))
    assert b"0 211.465 72 72 re\n0 0 0 rg\nf" in content
    content = _one(Rect(Box(0, 0, 10, 10), fill="paper", stroke="ink"))
    assert content.endswith(b"B")
    content = _one(Circle(50, 50, 10, stroke="accent"))
    assert content.count(b" c") == 4
    assert content.endswith(b" c h\nS")


def test_text_is_escaped_rotated_and_anchored_with_mono_widths() -> None:
    content = _one(Text(10, 10, "a (b) \\ ×", 10, font="mono"))
    assert rb"(a \(b\) \\ " + "×".encode("cp1252") + b") Tj ET" in content
    # Middle anchor: a 4-glyph mono word 10 mm high is 24 mm wide, so it starts 12 mm left of x.
    content = _one(Text(50, 50, "ABCD", 10, font="mono", anchor="middle"))
    assert b" 1 0 0 1 107.717 141.732 Tm" in content
    content = _one(Text(50, 50, "AB", 10, font="mono", rotate=90))
    assert b" 0 -1 1 0 141.732 141.732 Tm" in content


def test_text_rotated_anticlockwise_and_centred_starts_below_its_anchor() -> None:
    # rotate=-90 reads bottom to top: the baseline points up the page (PDF +y), the glyphs' up points left.
    content = _one(Text(50, 50, "AB", 10, font="mono", rotate=-90))
    assert b" 0 1 -1 0 141.732 141.732 Tm" in content
    # Centred: the 12 mm word starts 6 mm below the anchor (page y 56 mm, 44 mm = 124.724 pt from the bottom).
    content = _one(Text(50, 50, "AB", 10, font="mono", anchor="middle", rotate=-90))
    assert b" 0 1 -1 0 141.732 124.724 Tm" in content
    # Clockwise and centred: it starts 6 mm above the anchor.
    content = _one(Text(50, 50, "AB", 10, font="mono", anchor="middle", rotate=90))
    assert b" 0 -1 1 0 141.732 158.74 Tm" in content


def test_bold_display_text_uses_times_bold_and_the_title_is_utf16() -> None:
    sheet = Sheet(100, 100, (Text(0, 10, "Grid", 5, font="display", bold=True),), "t", "d")
    pdf = render_pdf([sheet], title="Mat 3 × 3")
    (content,) = _streams(pdf)
    assert b"/F6 " in content
    assert b"/BaseFont /Times-Bold " in pdf
    assert b"/Title <FEFF" + "Mat 3 × 3".encode("utf-16-be").hex().upper().encode() + b">" in pdf


def test_text_outside_winansi_is_refused_with_a_fix() -> None:
    with pytest.raises(ValueError, match="not in WinAnsi"):
        _one(Text(0, 10, "x − y", 3))


def test_centred_proportional_text_is_refused() -> None:
    with pytest.raises(ValueError, match="font='mono'"):
        _one(Text(0, 10, "Grid", 3, font="sans", anchor="middle"))


def test_groups_and_views_are_drawn_and_an_empty_document_is_refused() -> None:
    content = _one(View((Group((Line(0, 0, 1, 1),), id="g"),), 5, 5, Box(0, 0, 10, 10)))
    assert content.count(b" l S") == 1
    assert b" re W n" in content
    with pytest.raises(ValueError, match="at least one sheet"):
        render_pdf([], title="empty")


def test_mat_colours_are_the_docs_light_tokens() -> None:
    """The printed ink is the site's light theme (ADR-075): a change to the tokens must reach the mat."""
    tokens = (
        Path(__file__).resolve().parents[3] / "docs" / "assets" / "stylesheets" / "tokens.css"
    ).read_text(encoding="utf-8")
    # The light block comes first; cut at the dark theme's selector, not at a colour a new palette changes.
    light = tokens[: tokens.index('[data-md-color-scheme="slate"] {')]
    for role, token in (
        ("ink", "--color-text"),
        ("muted", "--color-text-muted"),
        ("subtle", "--color-text-subtle"),
        ("rule", "--color-border-strong"),
        ("accent", "--color-accent"),
    ):
        assert f"{token}: {COLOURS[role]};" in light, role
