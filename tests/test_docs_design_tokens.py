# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The docs site's colour tokens follow the ui-excellence skill and reach WCAG 2.2 AA in both themes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ROOT / "docs/assets/stylesheets/tokens.css"
SKILL = ROOT / ".claude/skills/ui-excellence/SKILL.md"
STYLESHEETS = sorted((ROOT / "docs/assets/stylesheets").glob("*.css"))

HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")
DECLARATION = re.compile(r"(--color-[\w-]+)\s*:\s*(#[0-9A-Fa-f]{6})\s*;")
SKILL_ROW = re.compile(
    r"^\| `(--color-[\w-]+)` \| `(#[0-9A-Fa-f]{6})` \| `(#[0-9A-Fa-f]{6})` \|", re.MULTILINE
)

TEXT = ("text", "text-muted", "text-subtle", "link", "accent", "success", "warning", "danger", "distinction")
BACKGROUNDS = ("bg", "surface", "surface-raised")
THEMES = ("light", "dark")


def block(css: str, selector: str) -> str:
    match = re.search(re.escape(selector) + r"\s*\{(?P<body>[^}]*)\}", css)
    assert match, f"{selector} block missing from {TOKENS.name}"
    return match["body"]


def palettes() -> dict[str, dict[str, str]]:
    css = TOKENS.read_text(encoding="utf-8")
    light = dict(DECLARATION.findall(block(css, ":root")))
    dark = dict(DECLARATION.findall(block(css, '[data-md-color-scheme="slate"]')))
    return {"light": light, "dark": dark}


def luminance(colour: str) -> float:
    """Relative luminance of an sRGB hex colour (WCAG 2.2 definition)."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize(
    ("a", "b", "ratio"),
    [("#000000", "#FFFFFF", 21.0), ("#FFFFFF", "#FFFFFF", 1.0), ("#767676", "#FFFFFF", 4.54)],
)
def test_contrast_matches_known_wcag_values(a: str, b: str, ratio: float) -> None:
    assert contrast(a, b) == pytest.approx(ratio, abs=0.01)


def test_both_themes_define_the_same_colour_tokens() -> None:
    light, dark = palettes().values()
    assert set(light) == set(dark)
    assert len(light) >= 15


def test_tokens_match_the_ui_excellence_skill() -> None:
    rows = SKILL_ROW.findall(SKILL.read_text(encoding="utf-8"))
    assert len(rows) >= 14, "the skill's colour table moved; update the parser"
    themes = palettes()
    for name, light, dark in rows:
        assert themes["light"][name].upper() == light.upper(), f"{name} (light) differs from the skill"
        assert themes["dark"][name].upper() == dark.upper(), f"{name} (dark) differs from the skill"


def test_distinction_grade_colour_matches_the_skill() -> None:
    skill = SKILL.read_text(encoding="utf-8")
    themes = palettes()
    expected = (
        f"`{themes['light']['--color-distinction']}` light / `{themes['dark']['--color-distinction']}` dark"
    )
    assert expected in skill


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("foreground", TEXT)
@pytest.mark.parametrize("background", BACKGROUNDS)
def test_text_tokens_reach_aa_on_every_surface(theme: str, foreground: str, background: str) -> None:
    colours = palettes()[theme]
    ratio = contrast(colours[f"--color-{foreground}"], colours[f"--color-{background}"])
    assert ratio >= 4.5, f"{theme}: {foreground} on {background} is {ratio:.2f}:1, needs 4.5:1"


@pytest.mark.parametrize("theme", THEMES)
def test_text_on_accent_reaches_aa(theme: str) -> None:
    colours = palettes()[theme]
    assert contrast(colours["--color-on-accent"], colours["--color-accent"]) >= 4.5


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("background", BACKGROUNDS)
def test_focus_ring_reaches_3_to_1_on_every_surface(theme: str, background: str) -> None:
    colours = palettes()[theme]
    ratio = contrast(colours["--color-focus"], colours[f"--color-{background}"])
    assert ratio >= 3.0, f"{theme}: focus on {background} is {ratio:.2f}:1, needs 3:1"


@pytest.mark.parametrize("theme", THEMES)
def test_component_borders_reach_3_to_1_against_the_page(theme: str) -> None:
    # WCAG 1.4.11: the border that outlines an input or button must stand out from the page around it.
    colours = palettes()[theme]
    assert contrast(colours["--color-border-strong"], colours["--color-bg"]) >= 3.0


@pytest.mark.parametrize("path", STYLESHEETS, ids=[p.name for p in STYLESHEETS])
def test_colours_are_only_defined_in_the_tokens_file(path: Path) -> None:
    if path == TOKENS:
        return
    css = path.read_text(encoding="utf-8")
    assert not HEX.search(css), f"{path.name}: use a var(--color-*) token instead of a hex colour"
    assert not re.search(r"\b(?:rgb|rgba|hsl|hsla)\(", css), f"{path.name}: colours belong in tokens.css"


def test_the_dark_theme_follows_the_material_scheme_attribute() -> None:
    mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert "scheme: slate" in mkdocs
    assert '[data-md-color-scheme="slate"]' in TOKENS.read_text(encoding="utf-8")
