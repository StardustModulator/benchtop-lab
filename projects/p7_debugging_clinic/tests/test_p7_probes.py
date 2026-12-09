# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Chapter 4's probes: the table, the command line, and every probe on real clinic cases."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from types import ModuleType

PROJECT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("p7_probes", PROJECT / "lesson" / "code" / "probes.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["p7_probes"] = module
    spec.loader.exec_module(module)
    return module


probes: Any = _load()


def test_the_table_has_a_header_units_and_a_row_per_case() -> None:
    row = probes.Probe("case-1", 50, 260.0, 8.67, 88.2, 0.08, 218.4)
    none = probes.Probe("case-2", 10, 130.0, 4.33, 172.0, 0.0, None)
    lines = probes.format_table([row, none]).splitlines()
    assert lines[0].split() == [
        "case",
        "episodes",
        "frames",
        "seconds",
        "peak",
        "speed",
        "wide",
        "grasps",
        "tracker",
        "travel",
    ]
    assert lines[2].split() == ["case-1", "50", "260", "8.7", "88", "8", "218"]
    assert lines[3].split() == ["case-2", "10", "130", "4.3", "172", "0", "–"]
    assert all(line == line.rstrip() for line in lines)


def test_a_folder_without_cases_exits_2_with_the_next_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert probes.main([str(tmp_path)]) == 2
    assert "benchtop clinic generate --seed N --out outputs/cases" in capsys.readouterr().err


@pytest.mark.slow
def test_the_probes_tell_the_doctor_silent_faults_from_a_clean_case(tmp_path: Path) -> None:
    from benchtop_lab.clinic import FAULTS, AssignedCase
    from benchtop_lab.clinic.build import build_case
    from benchtop_lab.clinic.write import write_case

    episodes = 8
    measured = {}
    for name, fault, clean in (
        ("clean", "calibration-offset", True),
        ("wrong-fps", "wrong-fps", False),
        ("leader-in-view", "leader-in-view", False),
        ("mixed-strategies", "mixed-strategies", False),
    ):
        case = AssignedCase("case-2", 2, FAULTS[fault], 11, False, 7_000)
        written = write_case(build_case(case, episodes, clean=clean), tmp_path / name, episodes=episodes)
        measured[name] = probes.probe(written.folder / "dataset", name)
    clean = measured["clean"]
    assert clean.episodes == episodes
    assert clean.tracker_travel_mm == 0
    assert measured["leader-in-view"].tracker_travel_mm > 50
    fps = measured["wrong-fps"]
    assert fps.frames == pytest.approx(clean.frames / 2, rel=0.1)
    assert fps.peak_speed > 1.6 * clean.peak_speed
    assert measured["mixed-strategies"].wide_grasps >= 0.25  # the odd seeds grip by the other faces
    assert clean.wide_grasps <= 0.125
    assert probes.main([str(tmp_path / "clean")]) == 0


def test_the_episode_listing_marks_and_lists_wide_grasps() -> None:
    text = probes.format_episodes([(0, 260, -43.2), (1, 260, 89.4), (2, 259, -0.4), (3, 260, -61.0)])
    lines = text.splitlines()
    assert lines[0].split() == ["episode", "frames", "grasp", "roll", "°", "wide"]
    assert lines[1].split() == ["0", "260", "-43"]
    assert lines[2].split() == ["1", "260", "89", "yes"]
    assert lines[3].split() == ["2", "259", "0"]  # no "-0"
    assert lines[4].split() == ["3", "260", "-61", "yes"]
    assert lines[-1] == "wide grasps: 2 of 4 episodes: 1, 3"
    assert probes.format_episodes([(0, 260, 10.0)]).endswith("wide grasps: 0 of 1 episodes: none")


def test_the_episode_listing_needs_one_case(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert probes.main(["--episodes", str(tmp_path)]) == 2
    assert "--episodes needs one case's folder" in capsys.readouterr().err
