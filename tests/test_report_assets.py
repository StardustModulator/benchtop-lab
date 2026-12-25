# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The report card's copied design assets stay identical to the docs site's (ui-excellence skill §1–§2)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "packages/benchtop-grade/src/benchtop_grade/report/assets"
TOKENS = ROOT / "docs/assets/stylesheets/tokens.css"
FONTS_CSS = ROOT / "docs/assets/stylesheets/fonts.css"
DECLARATION = re.compile(r"(--[\w-]+)\s*:\s*([^;]+);")
COLOUR = re.compile(r"(--color-[\w-]+)\s*:\s*(#[0-9A-Fa-f]{6})\s*;")
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def block(css: str, selector: str) -> str:
    match = re.search(re.escape(selector) + r"\s*\{(?P<body>[^}]*)\}", css)
    assert match, f"{selector} block missing"
    return match["body"]


def report_css() -> str:
    return (REPORT / "report.css").read_text(encoding="utf-8")


def test_light_colour_tokens_match_the_docs() -> None:
    docs = dict(COLOUR.findall(block(TOKENS.read_text(encoding="utf-8"), ":root")))
    report = dict(COLOUR.findall(block(report_css(), ":root")))
    assert report == docs


@pytest.mark.parametrize("selector", [':root[data-theme="dark"]', ':root:not([data-theme="light"])'])
def test_dark_colour_tokens_match_the_docs(selector: str) -> None:
    docs = dict(COLOUR.findall(block(TOKENS.read_text(encoding="utf-8"), '[data-md-color-scheme="slate"]')))
    report = dict(COLOUR.findall(block(report_css(), selector)))
    assert report == docs


def test_type_space_and_radius_tokens_match_the_docs() -> None:
    docs = dict(DECLARATION.findall(block(TOKENS.read_text(encoding="utf-8"), ":root")))
    report = dict(DECLARATION.findall(block(report_css(), ":root")))
    shared = [
        key for key in report if key.startswith(("--space-", "--radius-", "--tracking-", "--lh-", "--fs-"))
    ]
    assert len(shared) > 20
    for key in shared:
        if key == "--fs-display":  # fluid in the report: clamp() up to the docs' size
            assert docs[key].strip() in report[key]
            continue
        assert report[key].strip() == docs[key].strip(), key


def test_series_palette_is_okabe_ito() -> None:
    light = dict(DECLARATION.findall(block(report_css(), ":root")))
    assert [light[f"--series-{i}"].strip() for i in range(8)] == OKABE_ITO
    dark = dict(DECLARATION.findall(block(report_css(), ':root[data-theme="dark"]')))
    assert dark["--series-7"].strip() == "#F2F1EC"


def test_report_rules_use_tokens_not_colours() -> None:
    css = report_css()
    rules = css[css.index("/* Base ---") : css.index("@media print")]
    assert not re.search(r"#[0-9A-Fa-f]{3,6}\b", rules), "use var(--color-*) tokens in report rules"


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("instrument-serif-latin-normal.woff2", "instrument-serif"),
        ("instrument-serif-latin-italic.woff2", "instrument-serif"),
        ("geist-latin-wght-normal.woff2", "geist"),
        ("geist-mono-latin-wght-normal.woff2", "geist-mono"),
        ("Dune_Rise.woff2", "dune-rise"),
    ],
)
def test_embedded_fonts_are_the_docs_subsets(name: str, family: str) -> None:
    assert (REPORT / "fonts" / name).read_bytes() == (ROOT / "docs/assets/fonts" / family / name).read_bytes()


def test_font_licences_travel_with_the_fonts() -> None:
    assert (REPORT / "fonts/License-Dune-Rise.txt").read_bytes() == (
        ROOT / "docs/assets/fonts/dune-rise/License.txt"
    ).read_bytes()
    assert (REPORT / "fonts/OFL-instrument-serif.txt").read_bytes() == (
        ROOT / "docs/assets/fonts/instrument-serif/OFL.txt"
    ).read_bytes()
    assert (REPORT / "fonts/OFL-geist.txt").read_bytes() == (
        ROOT / "docs/assets/fonts/geist/OFL.txt"
    ).read_bytes()


def test_report_embeds_the_same_display_face_as_the_docs() -> None:
    from benchtop_grade.report.html import _font_css

    docs = FONTS_CSS.read_text(encoding="utf-8")
    css = _font_css()
    assert 'font-family: "Dune Rise"' in docs
    assert 'font-family: "Dune Rise"' in css
    assert "data:font/woff2;base64," in css
