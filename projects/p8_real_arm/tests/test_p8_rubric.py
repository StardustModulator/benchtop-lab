# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P8's rubric.yaml states PLAN §5.3's bars and grades a hand-in with them (ADR-063).

Without a real SO-101 the hand-ins below are synthetic: `checks.json` holds the values `benchtop real eval
--checks` and P8's checker write, and the artifacts are stand-in files. Each bar is tested from both sides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ArtifactCriterion, CheckCriterion, ReflectionCriterion, Rubric
from benchtop_grade.scoring import evaluate_grade
from benchtop_grade.submission import read_submission
from benchtop_real.calib import Thresholds
from benchtop_real.evaluation import CHECK_IDS, DEFAULT_TRIALS, PASS_LOWER_BOUND, ZONE_IDS

PROJECT: Final = Path(__file__).resolve().parents[1]

PASSING: Final[dict[str, float]] = {
    "calib_passed": 1,
    "calib_max_offset_deg": 2.4,
    "calib_matches_eval": 1,
    "dataset_episodes": 54,
    "doctor_errors": 0,
    "real_trials": 20,
    "real_complete": 1,
    "real_successes": 13,
    "real_success_rate": 0.65,
    "real_success_lb95": 0.4329,
    "real_zones_tested": 9,
    "real_zones_succeeded": 8,
    "real_videos": 20,
    "unfilmed_trials": 0,
    "sim_grade_nominal": 1,
}
"""A hand-in that clears every bar; 13 of 20 is the fewest successes whose lower bound reaches 40%."""


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _criteria(rubric: Rubric, level: str) -> list[object]:
    return [criterion for lvl, criterion in rubric.grades.by_level() if lvl == level]


def _checks(rubric: Rubric, level: str) -> set[tuple[str, str, float]]:
    return {(c.check, c.op, c.value) for c in _criteria(rubric, level) if isinstance(c, CheckCriterion)}


def _artifacts(rubric: Rubric, level: str) -> set[str]:
    return {c.artifact for c in _criteria(rubric, level) if isinstance(c, ArtifactCriterion)}


def test_the_rubric_names_this_folder_and_grades_no_policy(rubric: Rubric) -> None:
    assert rubric.project == PROJECT.name == "p8_real_arm"
    assert rubric.grades_policy is False
    assert rubric.suites == []


def test_the_real_checks_are_the_ones_real_eval_writes(rubric: Rubric) -> None:
    descriptions = {check.id: check.description for check in rubric.checks}
    assert {key: descriptions.get(key) for key in CHECK_IDS} == CHECK_IDS
    assert set(descriptions) - set(CHECK_IDS) == {
        "calib_passed",
        "calib_max_offset_deg",
        "calib_matches_eval",
        "dataset_episodes",
        "doctor_errors",
        "unfilmed_trials",
        "sim_grade_nominal",
    }


def test_the_checks_are_the_ones_the_checker_measures_in_order(rubric: Rubric) -> None:
    from benchtop_lab.checkers import checker_for
    from benchtop_lab.checkers.p8_real_arm import CHECKS

    assert tuple(check.id for check in rubric.checks) == CHECKS
    assert checker_for(rubric.project) is not None


def test_pass_is_plans_calibration_dataset_and_twenty_filmed_trials(rubric: Rubric) -> None:
    assert _checks(rubric, "pass") == {
        ("calib_passed", ">=", 1),
        ("calib_max_offset_deg", "<", Thresholds().degrees),
        ("calib_matches_eval", ">=", 1),
        ("dataset_episodes", ">=", 50),
        ("doctor_errors", "<=", 0),
        ("real_trials", ">=", DEFAULT_TRIALS),
        ("real_complete", ">=", 1),
        ("real_success_lb95", ">=", PASS_LOWER_BOUND),
        ("real_videos", ">=", DEFAULT_TRIALS),
        ("unfilmed_trials", "<=", 0),
    }
    assert Thresholds().degrees == 3.0, "PLAN §5.3: calibration offsets < 3° on all joints"
    assert _artifacts(rubric, "pass") == {"calib_report", "real_dataset", "doctor_report", "real_eval_log"}


def test_merit_is_the_zone_map_and_distinction_the_sim_comparison(rubric: Rubric) -> None:
    assert _checks(rubric, "merit") == {("real_zones_tested", ">=", len(ZONE_IDS))}
    assert _artifacts(rubric, "merit") == {"zone_map"}
    assert _checks(rubric, "distinction") == {("sim_grade_nominal", ">=", 1)}
    assert _artifacts(rubric, "distinction") == {"sim_dataset", "sim_grade"}
    reflections = {
        (c.reflection, c.min_words)
        for c in rubric.grades.distinction + rubric.grades.merit
        if isinstance(c, ReflectionCriterion)
    }
    assert reflections == {("zones", 150), ("sim_vs_real", 250)}


def test_the_artifact_paths_are_where_the_lesson_writes_them(rubric: Rubric) -> None:
    paths = {artifact.id: getattr(artifact, "path", None) for artifact in rubric.artifacts}
    assert paths == {
        "calib_report": "outputs/calib-check/calib-check.json",
        "real_dataset": "outputs/real-dataset",
        "doctor_report": "outputs/real-dataset-doctor/doctor-report.json",
        "real_eval_log": "outputs/real-eval/real-eval.json",
        "zone_map": "outputs/real-eval/zone-heatmap.svg",
        "sim_dataset": "outputs/sim-twin-dataset",
        "sim_grade": "outputs/sim-grade/results.json",
    }
    lesson = "\n".join(page.read_text(encoding="utf-8") for page in (PROJECT / "lesson").glob("*.md"))
    for path in paths.values():
        assert path is not None
        assert path.removesuffix("/results.json").removesuffix("/doctor-report.json") in lesson, path


def _hand_in(
    folder: Path, checks: dict[str, float], *, words: int = 250, skip: frozenset[str] = frozenset()
) -> None:
    (folder / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
    files = {
        "calib_report": "outputs/calib-check/calib-check.json",
        "doctor_report": "outputs/real-dataset-doctor/doctor-report.json",
        "real_eval_log": "outputs/real-eval/real-eval.json",
        "zone_map": "outputs/real-eval/zone-heatmap.svg",
        "sim_grade": "outputs/sim-grade/results.json",
        "real_dataset": "outputs/real-dataset/meta/info.json",
        "sim_dataset": "outputs/sim-twin-dataset/meta/info.json",
    }
    for artifact, path in files.items():
        if artifact in skip:
            continue
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        text = '<svg xmlns="http://www.w3.org/2000/svg"/>' if path.endswith(".svg") else "{}"
        target.write_text(text, encoding="utf-8")
    answer = " ".join(["word"] * words)
    reflections = f"## zones\n\n{answer}\n\n## sim_vs_real\n\n{answer}\n"
    (folder / "reflections.md").write_text(reflections, encoding="utf-8")


def _level(rubric: Rubric, folder: Path) -> str:
    return evaluate_grade(rubric, [], read_submission(folder, rubric)).level


def test_a_complete_hand_in_earns_distinction(rubric: Rubric, tmp_path: Path) -> None:
    _hand_in(tmp_path, PASSING)
    assert _level(rubric, tmp_path) == "distinction"


def test_distinction_needs_the_sim_twin_and_a_long_enough_comparison(rubric: Rubric, tmp_path: Path) -> None:
    _hand_in(tmp_path, PASSING, skip=frozenset({"sim_grade"}))
    assert _level(rubric, tmp_path) == "merit"
    (tmp_path / "short").mkdir()
    _hand_in(tmp_path / "short", PASSING, words=200)
    assert _level(rubric, tmp_path / "short") == "merit", "200 words is a merit reflection, not distinction"
    (tmp_path / "practice").mkdir()
    _hand_in(tmp_path / "practice", PASSING | {"sim_grade_nominal": 0})
    assert _level(rubric, tmp_path / "practice") == "merit", (
        "a practice or expert sim grade is not the twin's"
    )


def test_merit_needs_the_zone_map(rubric: Rubric, tmp_path: Path) -> None:
    _hand_in(tmp_path, PASSING, skip=frozenset({"zone_map"}))
    assert _level(rubric, tmp_path) == "pass"


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"calib_max_offset_deg": 3.0}, "3.0° is not below 3°"),
        ({"calib_passed": 0}, "a failed or rehearsed calibration check"),
        ({"dataset_episodes": 49}, "fewer than 50 demonstrations"),
        ({"doctor_errors": 1}, "the doctor found an error"),
        ({"real_successes": 12, "real_success_rate": 0.6, "real_success_lb95": 0.3866}, "12 of 20"),
        (
            {"real_trials": 3, "real_successes": 3, "real_success_rate": 1.0, "real_success_lb95": 0.4385},
            "3 of 3",
        ),
        ({"real_complete": 0}, "an unfinished run"),
        ({"real_videos": 19}, "a trial without its video"),
        ({"unfilmed_trials": 1}, "one of the trials has no video of its own"),
        ({"calib_matches_eval": 0}, "the checked follower is not the evaluated one"),
    ],
)
def test_each_pass_bar_fails_a_hand_in_that_misses_it(
    rubric: Rubric, tmp_path: Path, change: dict[str, float], why: str
) -> None:
    _hand_in(tmp_path, PASSING | change)
    assert _level(rubric, tmp_path) == "fail", why


def test_a_missing_check_value_is_not_met(rubric: Rubric, tmp_path: Path) -> None:
    """Until P8's checker measures them, absent calibration values must fail, never pass by default."""
    _hand_in(tmp_path, {k: v for k, v in PASSING.items() if not k.startswith("calib_")})
    assert _level(rubric, tmp_path) == "fail"


def test_the_passing_example_is_the_smallest_real_pass() -> None:
    from benchtop_core.stats import wilson_interval

    assert wilson_interval(13, 20).low == pytest.approx(PASSING["real_success_lb95"], abs=1e-4)
    assert wilson_interval(13, 20).low >= PASS_LOWER_BOUND > wilson_interval(12, 20).low


def test_merit_needs_every_zone_tested_and_a_long_enough_zones_answer(rubric: Rubric, tmp_path: Path) -> None:
    _hand_in(tmp_path, PASSING | {"real_zones_tested": 8})
    assert _level(rubric, tmp_path) == "pass", "eight zones is no map of nine"
    (tmp_path / "short").mkdir()
    _hand_in(tmp_path / "short", PASSING)
    answer = " ".join(["word"] * 149)
    reflections = f"## zones\n\n{answer}\n\n## sim_vs_real\n\n{' '.join(['word'] * 250)}\n"
    (tmp_path / "short" / "reflections.md").write_text(reflections, encoding="utf-8")
    assert _level(rubric, tmp_path / "short") == "pass", "149 words is one short of Merit"


@pytest.mark.parametrize("artifact", ["calib_report", "real_dataset", "doctor_report", "real_eval_log"])
def test_each_pass_artifact_is_required(rubric: Rubric, tmp_path: Path, artifact: str) -> None:
    _hand_in(tmp_path, PASSING, skip=frozenset({artifact}))
    assert _level(rubric, tmp_path) == "fail"


@pytest.mark.parametrize(
    "check",
    [
        "dataset_episodes",
        "doctor_errors",
        "real_videos",
        "real_complete",
        "calib_matches_eval",
        "unfilmed_trials",
    ],
)
def test_each_unmeasured_pass_check_fails(rubric: Rubric, tmp_path: Path, check: str) -> None:
    _hand_in(tmp_path, {key: value for key, value in PASSING.items() if key != check})
    assert _level(rubric, tmp_path) == "fail"


def test_the_calibration_check_names_the_default_thresholds(rubric: Rubric) -> None:
    description = next(check.description for check in rubric.checks if check.id == "calib_passed")
    defaults = Thresholds()
    assert (
        f"{defaults.degrees:.0f}° for the arm joints, {defaults.gripper:.0f} points for the gripper"
        in description
    )
