# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/p5_lesson_figures.py: the committed figures, their text alternatives, the CLI and (slow) a rerun."""

from __future__ import annotations

import copy
import json
import re
from typing import TYPE_CHECKING, Any

import pytest

from p5_lesson_figures import FIGURES, RECORD, figures, main, measure, paths_figure, stale, sweep_figure

if TYPE_CHECKING:
    from pathlib import Path


def _record() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(RECORD.read_text(encoding="utf-8"))
    return data


def test_the_committed_figures_are_drawn_from_the_committed_record() -> None:
    assert stale() == []
    assert set(figures()) == {FIGURES / "paths.svg", FIGURES / "sweep.svg"}


def test_check_reports_a_stale_figure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--check"]) == 0
    monkeypatch.setattr("p5_lesson_figures.stale", lambda: [FIGURES / "sweep.svg"])
    assert main(["--check"]) == 1
    assert "sweep.svg is out of date" in capsys.readouterr().out


def test_the_sweep_figure_states_the_measurement_in_its_description() -> None:
    svg = sweep_figure(_record())
    description = re.search(r"<desc[^>]*>(.*?)</desc>", svg, re.S)
    assert description
    text = description[1]
    assert "on the same 10 seeds" in text
    assert "succeed 10 and 10 times" in text
    assert "(w = 0.5) 0 times" in text
    assert "Weights from 0.2 to 0.7 never succeed" in text
    for label in ("1.0 · left expert", "0.0 · right expert", "0.5 · the average"):
        assert label in svg


def test_the_sweep_figure_follows_a_changed_record() -> None:
    record = copy.deepcopy(_record())
    for row in record["sweep"]:
        row["successes"] = row["episodes"]
    assert "Weights from none" in sweep_figure(record)  # no failing weight: the sentence still reads


def test_the_paths_figure_names_each_outcome_and_uses_only_theme_classes() -> None:
    record = _record()
    svg = paths_figure(record)
    average = record["paths"]["runs"]["average"]
    assert f"the average: fails, {average['contact_steps']} steps on the wall" in svg
    assert "left route: success" in svg
    assert "right route: success" in svg
    assert 'aria-labelledby="p5-paths-t p5-paths-d"' in svg
    assert "style=" not in svg
    assert not re.search(r"#[0-9a-fA-F]{6}", svg)  # no hard-coded colour: the site's tokens colour it
    # each route has its own dash pattern as well as its colour (no colour-only encoding)
    assert {"line s0", "line s1 dash", "line s2 dot"} <= set(re.findall(r'class="(line [^"]+)"', svg))


@pytest.mark.slow
def test_a_rerun_reproduces_the_recorded_seed_0(tmp_path: Path) -> None:
    """The simulator is deterministic: seed 0 at weights 0, 0.5 and 1 gives the recorded rows and paths."""
    fresh = measure(seeds=(0,), weights=(0.0, 0.5, 1.0))
    recorded = _record()
    assert fresh["paths"] == recorded["paths"]
    by_weight = {row["weight"]: row for row in fresh["sweep"]}
    assert by_weight[0.5]["successes"] == 0
    assert by_weight[0.5]["routes"] == {"left": 0, "right": 0, "none": 1}
    assert by_weight[0.0]["routes"]["right"] == by_weight[1.0]["routes"]["left"] == 1
    (tmp_path / "fresh.json").write_text(json.dumps(fresh), encoding="utf-8")  # JSON-serialisable
