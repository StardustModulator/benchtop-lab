# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/p8_lesson_figures.py: the committed bench figure, its geometry, its text alternative and the CLI."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest  # noqa: TC002  (fixtures' types at runtime, as in test_p5_lesson_figures.py)

from benchtop_sim.scene import SceneSpec
from benchtop_sim.tasks._box import BOX_HALF_EXTENTS
from p8_lesson_figures import BOX_MM, CAMERA_AIM_MM, CAMERA_MM, FIGURE, ROOT, bench_figure, main, stale

if TYPE_CHECKING:
    from pathlib import Path


def test_the_committed_figure_is_up_to_date() -> None:
    assert stale() == []


def test_check_reports_a_stale_figure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--check"]) == 0
    monkeypatch.setattr("p8_lesson_figures.stale", lambda: [FIGURE])
    assert main(["--check"]) == 1
    assert "bench.svg is out of date" in capsys.readouterr().out


def test_the_camera_box_and_lights_are_where_the_simulator_puts_them() -> None:
    scene = SceneSpec()
    front = scene.cameras["front"]
    assert tuple(round(v * 1000) for v in front.pos) == CAMERA_MM
    assert tuple(round(v * 1000) for v in front.lookat) == CAMERA_AIM_MM
    assert round(2 * BOX_HALF_EXTENTS[0] * 1000) == BOX_MM
    lights = {light.name: light.pos for light in scene.lights}
    assert lights["key"][1] < 0 < lights["fill"][1]  # key on the robot's right, fill on its left
    assert abs(lights["key"][2] - 1.5) < 0.2  # "about 1.5 m up"


def test_the_figure_has_a_text_alternative_and_every_zone() -> None:
    svg = bench_figure()
    assert 'role="img"' in svg
    assert 'aria-labelledby="p8-bench-t p8-bench-d"' in svg
    description = re.search(r"<desc[^>]*>(.*?)</desc>", svg, re.S)
    assert description
    assert (
        "390 mm beyond the grid\u2019s far edge and 200 mm to the robot\u2019s right, 400 mm up"
        in description[1]
    )
    for zone in ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"):
        assert f">{zone}</text>" in svg


def test_the_figure_uses_only_theme_classes() -> None:
    svg = bench_figure()
    assert "#" not in re.sub(r"<(title|desc)[^>]*>.*?</\1>", "", svg, flags=re.S)  # no hard-coded colours
    assert "style=" not in svg


def test_chapter_3_includes_the_figure() -> None:
    chapter = ROOT / "projects/p8_real_arm/lesson/03-record-real-demonstrations.md"
    text = chapter.read_text(encoding="utf-8")
    assert '--8<-- "projects/p8_real_arm/lesson/figures/bench.svg"' in text


def test_main_writes_the_figure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "figures" / "bench.svg"
    monkeypatch.setattr("p8_lesson_figures.FIGURE", target)
    monkeypatch.setattr("p8_lesson_figures.ROOT", tmp_path)
    assert main([]) == 0
    assert target.read_text(encoding="utf-8") == bench_figure()
