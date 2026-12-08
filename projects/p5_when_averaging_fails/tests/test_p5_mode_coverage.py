# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`mode_coverage.py`: P5's mode-coverage reading of a results.json, positive and adversarial cases.

Mode coverage is met when both routes are used and each has between 25 % and 75 % of the successful
episodes, inclusive (the rubric's two `route_share` criteria). The recorded practice grade of chapter 3
(`reference/stand-ins-results.json`) must still produce the output chapter 3 quotes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Final

import pytest

from benchtop_grade.documents import load_results
from benchtop_grade.models import EpisodeMetrics, EpisodeRecord
from benchtop_grade.scoring import route_shares

PROJECT: Final = Path(__file__).resolve().parents[1]
REFERENCE: Final = PROJECT / "reference"


def _module() -> Any:
    spec = importlib.util.spec_from_file_location("p5_mode_coverage", PROJECT / "mode_coverage.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


mc: Final = _module()


def _episode(seed: int, *, success: bool, route: str | None, contact: int | None = 0) -> EpisodeRecord:
    return EpisodeRecord(
        seed=seed,
        success=success,
        stage_reached="place" if success else "grasp",
        steps=290,
        metrics=EpisodeMetrics(route=route, collisions_with_obstacle=contact),
    )


def _episodes(left: int, right: int, failed: int = 0, *, contact: int = 0) -> list[EpisodeRecord]:
    episodes = [_episode(i, success=True, route="left") for i in range(left)]
    episodes += [_episode(100 + i, success=True, route="right") for i in range(right)]
    episodes += [_episode(200 + i, success=False, route="none", contact=contact) for i in range(failed)]
    return episodes


def test_counts_successes_by_route_failures_and_contact() -> None:
    episodes = [
        *_episodes(3, 2),
        _episode(7, success=False, route="none", contact=120),
        _episode(8, success=False, route="left", contact=4),
        _episode(9, success=False, route="none", contact=0),
    ]
    item = mc.coverage("diffusion", "nominal", episodes)
    assert (item.episodes, item.successes) == (8, 5)
    assert item.routes == {"left": 3, "right": 2}
    assert item.failed_routes == {"left": 1, "right": 0, "none": 2}
    assert item.touched == 2
    assert item.contact_steps == (120, 4)
    assert item.share("left") == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("left", "right", "covered"),
    [
        (50, 50, True),  # a fair policy
        (25, 75, True),  # both band edges are inside (inclusive)
        (75, 25, True),
        (3, 1, True),  # 75 % with only four successes still meets the point-estimate rule
        (100, 0, False),  # collapsed onto one mode: LeftOnly
        (0, 40, False),
        (24, 76, False),  # just outside
        (76, 24, False),
        (1, 99, False),  # both routes used is not enough
    ],
)
def test_covered_is_the_rubrics_band_on_the_successes(left: int, right: int, covered: bool) -> None:
    item = mc.coverage("diffusion", "nominal", _episodes(left, right, failed=7))
    assert item.covered is covered


@pytest.mark.parametrize(("left", "right"), [(50, 50), (25, 75), (100, 0), (24, 76), (3, 1)])
def test_covered_agrees_with_the_graders_route_shares(left: int, right: int) -> None:
    episodes = _episodes(left, right, failed=3)
    shares = route_shares(episodes)
    assert shares is not None
    grader_met = min(shares.values()) >= mc.BAND[0] and max(shares.values()) <= mc.BAND[1]
    assert mc.coverage("p", "s", episodes).covered is grader_met


def test_failures_do_not_count_towards_a_route_share() -> None:
    # 10 left successes and 30 right *failures*: every success went left, so the band is not met.
    episodes = _episodes(10, 0) + [_episode(300 + i, success=False, route="right") for i in range(30)]
    item = mc.coverage("act", "nominal", episodes)
    assert item.share("left") == 1.0
    assert item.covered is False


def test_without_a_success_coverage_is_not_measured() -> None:
    item = mc.coverage("act", "nominal", _episodes(0, 0, failed=5, contact=280))
    assert item.share("left") is None
    assert item.share_interval("left") is None
    assert item.covered is False
    report = "\n".join(mc.format_coverage(item))
    assert "not measured: no successful episode to take a route" in report
    assert "successes by route" not in report
    assert "touched the wall   5/5" in report


def test_share_interval_is_wilson_on_the_successes() -> None:
    interval = mc.coverage("p", "s", _episodes(30, 30)).share_interval("left")
    assert interval is not None
    assert interval.low < 0.5 < interval.high
    assert interval.low == pytest.approx(0.3767, abs=1e-3)


def test_no_episodes_and_a_missing_route_are_refused() -> None:
    with pytest.raises(ValueError, match="has no episodes"):
        mc.coverage("p", "s", [])
    with pytest.raises(ValueError, match="has no route"):
        mc.coverage("p", "s", [_episode(5, success=True, route=None)])


@pytest.mark.parametrize(("success", "route"), [(True, "none"), (True, "up"), (False, "sideways")])
def test_an_impossible_route_is_refused_with_its_seed(success: bool, route: str) -> None:
    with pytest.raises(ValueError, match=r"seed 42 has route '\w+'.*Grade again"):
        mc.coverage("p", "s", [_episode(42, success=success, route=route)])


def test_a_missing_contact_count_reads_as_no_contact() -> None:
    item = mc.coverage("p", "s", [_episode(1, success=True, route="left", contact=None)])
    assert item.touched == 0
    assert item.contact_steps == ()


def test_the_report_compares_contact_with_newcombe() -> None:
    averaging = mc.coverage("act", "nominal", _episodes(0, 0, failed=30, contact=200))
    clean = mc.coverage("diffusion", "nominal", _episodes(15, 15))
    report = mc.format_report([clean, averaging])
    assert report.endswith("\n")
    last = report.rstrip().splitlines()[-1]
    assert last.startswith("touched the wall, diffusion − act: -1.00 [")
    assert last.endswith("a real difference")
    same = mc.format_report([clean, mc.coverage("act", "nominal", _episodes(15, 15))])
    assert same.rstrip().endswith("could be noise (the interval includes 0)")


def test_the_recorded_practice_grade_gives_the_recorded_report() -> None:
    results = load_results(REFERENCE / "stand-ins-results.json")
    report = mc.format_report(mc.from_results(results))
    assert report == (REFERENCE / "mode-coverage.txt").read_text(encoding="utf-8")


def test_from_results_names_the_suites_it_has() -> None:
    results = load_results(REFERENCE / "stand-ins-results.json")
    assert [item.policy for item in mc.from_results(results, "nominal")] == ["diffusion", "act"]
    wanted = r"No policy was graded on suite 'exam'\. Suites in this file: nominal"
    with pytest.raises(ValueError, match=wanted):
        mc.from_results(results, "exam")


def test_main_prints_the_report_or_a_one_line_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert mc.main([str(REFERENCE / "stand-ins-results.json")]) == 0
    assert capsys.readouterr().out == (REFERENCE / "mode-coverage.txt").read_text(encoding="utf-8")
    assert mc.main([str(tmp_path / "missing.json")]) == 1
    error = capsys.readouterr().err
    assert error.startswith("mode_coverage.py: ")
    assert mc.main([str(REFERENCE / "stand-ins-results.json"), "--suite", "exam"]) == 1
    assert "Suites in this file: nominal" in capsys.readouterr().err
