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


# Mixed backgrounds used in theme.css: (CSS expression, colour, strength, base). Each must stay readable.
THEME = (ROOT / "docs/assets/stylesheets/theme.css").read_text(encoding="utf-8")
CODE_TOKENS = ("text", "text-muted", "accent", "success", "danger", "distinction", "warning", "link")
STATUS = ("accent", "success", "warning", "danger", "distinction")


def mix(top: str, base: str, strength: float) -> str:
    """`color-mix(in srgb, top strength, base)` as a hex colour."""
    channels = [
        round(strength * int(top[i : i + 2], 16) + (1 - strength) * int(base[i : i + 2], 16))
        for i in (1, 3, 5)
    ]
    return "#" + "".join(f"{c:02X}" for c in channels)


def test_mixed_backgrounds_in_the_theme_are_the_ones_tested_here() -> None:
    assert "color-mix(in srgb, var(--color-accent) 6%, var(--color-surface-raised))" in THEME
    assert "color-mix(in srgb, var(--color-warning) 20%, var(--color-bg))" in THEME
    assert "color-mix(in srgb, var(--callout) var(--tint-strength), var(--color-bg))" in THEME


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("token", CODE_TOKENS)
def test_code_tokens_reach_aa_on_highlighted_lines(theme: str, token: str) -> None:
    colours = palettes()[theme]
    line = mix(colours["--color-accent"], colours["--color-surface-raised"], 0.06)
    ratio = contrast(colours[f"--color-{token}"], line)
    assert ratio >= 4.5, f"{theme}: {token} on a highlighted line is {ratio:.2f}:1"


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("token", ["text", "text-muted", "link"])
def test_text_inside_marks_reaches_aa(theme: str, token: str) -> None:
    colours = palettes()[theme]
    mark = mix(colours["--color-warning"], colours["--color-bg"], 0.20)
    assert contrast(colours[f"--color-{token}"], mark) >= 4.5


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("status", STATUS)
@pytest.mark.parametrize("token", ["text", "text-muted", "text-subtle", "link"])
def test_text_inside_callouts_reaches_aa(theme: str, status: str, token: str) -> None:
    colours = palettes()[theme]
    css = TOKENS.read_text(encoding="utf-8")
    selector = ":root" if theme == "light" else '[data-md-color-scheme="slate"]'
    match = re.search(r"--tint-strength:\s*(\d+)%", block(css, selector))
    assert match
    tint = mix(colours[f"--color-{status}"], colours["--color-bg"], int(match[1]) / 100)
    ratio = contrast(colours[f"--color-{token}"], tint)
    assert ratio >= 4.5, f"{theme}: {token} in a {status} callout is {ratio:.2f}:1"


RAMP_ROW = re.compile(r"^\| (glacier|graphite) ((?:\| `#[0-9A-F]{6}` )+)\|$", re.MULTILINE)
STEPS = (100, 200, 300, 400, 500, 600, 700, 800, 900)


def test_tonal_ramps_match_the_skill() -> None:
    rows = RAMP_ROW.findall(SKILL.read_text(encoding="utf-8"))
    assert [hue for hue, _ in rows] == ["glacier", "graphite"], "the skill's ramp table moved"
    root = block(TOKENS.read_text(encoding="utf-8"), ":root")
    declared = dict(re.findall(r"--([a-z]+-\d+):\s*(#[0-9A-F]{6});", root))
    ramps = {name for name in declared if not name.startswith("series-")}
    assert ramps == {f"{hue}-{step}" for hue, _ in rows for step in STEPS}, "a ramp the skill does not list"
    for hue, cells in rows:
        values = re.findall(r"#[0-9A-F]{6}", cells)
        assert len(values) == len(STEPS), hue
        for step, value in zip(STEPS, values, strict=True):
            assert declared[f"{hue}-{step}"] == value, f"--{hue}-{step} differs from the skill"
        assert [luminance(v) for v in values] == sorted((luminance(v) for v in values), reverse=True), (
            f"{hue} ramp is not ordered light to dark"
        )
