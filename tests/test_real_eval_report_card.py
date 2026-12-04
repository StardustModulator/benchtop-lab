# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A real evaluation reaches the grader's report card through `checks.json` and the heatmap artifact.

`benchtop_real` and `benchtop_grade` are siblings that never import each other (ARCHITECTURE §2), so
these tests hold the contract between them: the real failure categories extend the simulator's taxonomy with
the same ids and titles (a sim-versus-real comparison can match them up), and a P8-style rubric grades the
numbers and the figure `benchtop real eval --checks` writes.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from real_eval_examples import entry, example_log
from typer.testing import CliRunner

from benchtop_grade.models import FAILURE_CATEGORIES as SIM_CATEGORIES
from benchtop_grade.models import Rubric
from benchtop_grade.scoring import evaluate_grade
from benchtop_grade.submission import read_checks, read_submission
from benchtop_grade.taxonomy import CATEGORY_INFO as SIM_INFO
from benchtop_lab.cli import app
from benchtop_real.evaluation import CATEGORY_INFO, CHECK_IDS, FAILURE_CATEGORIES, check_values, zone_heatmap

if TYPE_CHECKING:
    from pathlib import Path


def test_real_failure_categories_extend_the_simulators_taxonomy() -> None:
    assert FAILURE_CATEGORIES[: len(SIM_CATEGORIES)] == SIM_CATEGORIES
    assert FAILURE_CATEGORIES[len(SIM_CATEGORIES) :] == ("safety_stop", "other")
    for category in SIM_CATEGORIES:
        assert CATEGORY_INFO[category].title == SIM_INFO[category].title


def _p8_rubric() -> Rubric:
    data: dict[str, Any] = {
        "project": "p8_real_arm",
        "title": "Real arm capstone",
        "task": "pick_place",
        "policy_inputs": ["state", "front"],
        "suites": [{"id": "sim", "episodes": 50}],
        "grades": {
            "pass": [
                {"check": "real_trials", "op": ">=", "value": 20},
                {"check": "real_complete", "op": ">=", "value": 1},
                {"check": "real_success_lb95", "op": ">=", "value": 0.40},
            ],
            "merit": [
                {"artifact": "zone_map"},
                {"check": "real_zones_tested", "op": ">=", "value": 9},
            ],
        },
        "artifacts": [
            {"id": "zone_map", "kind": "image", "path": "outputs/real-eval/zone-heatmap.svg"},
        ],
        "checks": [{"id": check_id, "description": text} for check_id, text in CHECK_IDS.items()],
    }
    return Rubric.model_validate(data)


def _submit(folder: Path, values: dict[str, float], svg: str | None) -> None:
    (folder / "outputs" / "real-eval").mkdir(parents=True, exist_ok=True)
    (folder / "checks.json").write_text(json.dumps(values), encoding="utf-8")
    if svg is not None:
        (folder / "outputs" / "real-eval" / "zone-heatmap.svg").write_text(svg, encoding="utf-8")


def test_a_p8_rubric_grades_a_real_evaluation(tmp_path: Path) -> None:
    log = example_log()
    rubric = _p8_rubric()
    _submit(tmp_path, check_values(log, tmp_path), zone_heatmap(log))
    grade = evaluate_grade(rubric, [], read_submission(tmp_path, rubric))
    assert grade.level == "merit"
    assert [criterion.met for criterion in grade.criteria] == [True, True, True, True, True]
    assert grade.criteria[2].observed == log.summary.lb95


def test_twelve_of_twenty_is_not_a_pass(tmp_path: Path) -> None:
    log = example_log([entry("success")] * 12 + [entry("failure", "misplaced")] * 8)
    rubric = _p8_rubric()
    _submit(tmp_path, check_values(log, tmp_path), zone_heatmap(log))
    grade = evaluate_grade(rubric, [], read_submission(tmp_path, rubric))
    assert grade.level == "fail", "PLAN §7.2: on 20 real trials a lower bound of 0.40 needs 13 successes"
    log = example_log([entry("success")] * 13 + [entry("failure", "misplaced")] * 7)
    _submit(tmp_path, check_values(log, tmp_path), zone_heatmap(log))
    assert evaluate_grade(rubric, [], read_submission(tmp_path, rubric)).level == "merit"


def test_a_short_run_does_not_pass_on_a_lucky_lower_bound(tmp_path: Path) -> None:
    log = example_log([entry("success")] * 3 + [None])
    assert log.summary.lb95 is not None
    assert log.summary.lb95 > 0.40
    rubric = _p8_rubric()
    _submit(tmp_path, check_values(log, tmp_path), zone_heatmap(log))
    grade = evaluate_grade(rubric, [], read_submission(tmp_path, rubric))
    assert grade.level == "fail", "3 of 3 has a lower bound of 43%, but P8 asks for 20 trials"
    assert grade.criteria[0].met is False
    assert grade.criteria[4].met is False, "three trials cannot cover nine zones"


def test_an_unfinished_run_of_twenty_is_not_a_pass(tmp_path: Path) -> None:
    log = example_log([entry("success")] * 20 + [None], trials=27)
    assert not log.complete
    rubric = _p8_rubric()
    _submit(tmp_path, check_values(log, tmp_path), zone_heatmap(log))
    grade = evaluate_grade(rubric, [], read_submission(tmp_path, rubric))
    assert grade.level == "fail", "the report calls it provisional; the grade must agree"
    assert [criterion.met for criterion in grade.criteria[:3]] == [True, False, True]


def test_the_cli_writes_checks_the_grader_reads(tmp_path: Path) -> None:
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / "arm.json").write_text("{}", encoding="utf-8")
    checks = tmp_path / "project" / "checks.json"
    args = [
        "real",
        "eval",
        "--task",
        "pick_place",
        "--policy",
        "p",
        "--robot-id",
        "arm",
        "--calibration-dir",
        str(calibration),
        "--trials",
        "9",
        "--checks",
        str(checks),
        "--out",
        str(tmp_path / "eval"),
    ]
    result = CliRunner().invoke(app, args, input="s\n\n\n" * 9, env={"NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    values = read_checks(checks)
    assert set(values) == set(CHECK_IDS)
    assert values["real_trials"] == 9
    assert values["real_zones_tested"] == 9
