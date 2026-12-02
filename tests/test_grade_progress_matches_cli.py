# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_grade.progress` duplicates the CLI's theme and colour rules (grade cannot import
`benchtop_lab`, which sits above it). This cross-package test keeps the two copies equal (ADR-032)."""

from __future__ import annotations

from benchtop_grade.progress import STATUS_GLYPHS, THEME, colour_settings
from benchtop_lab.console import STATUS_GLYPHS as LAB_GLYPHS
from benchtop_lab.console import THEME as LAB_THEME
from benchtop_lab.console import colour_settings as lab_colour


def test_colour_settings_match_the_cli() -> None:
    assert {name: str(style) for name, style in THEME.styles.items()} == {
        name: str(style) for name, style in LAB_THEME.styles.items()
    }
    assert dict(STATUS_GLYPHS) == dict(LAB_GLYPHS)
    environments: list[dict[str, str]] = [
        {},
        {"NO_COLOR": "1"},
        {"NO_COLOR": "1", "FORCE_COLOR": "1"},
        {"FORCE_COLOR": "1"},
        {"FORCE_COLOR": "0"},
        {"FORCE_COLOR": "false"},
        {"FORCE_COLOR": ""},
        {"FORCE_COLOR": "  "},
    ]
    for env in environments:
        grade = colour_settings(env)
        lab = lab_colour(env)
        assert (grade.no_color, grade.force_terminal) == (lab.no_color, lab.force_terminal)
