# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's reference run: the recorded hand-in earns Distinction, and every recorded file agrees with the others.

`reference/` holds the outputs of one run of the project (its README says which command made each file): the
scaling experiment of chapter 7 and the official grade of both policies with the solution's reflections. The
checkpoints and datasets are not in the repository, so these tests re-score what was recorded with the
current grader and rubric rather than re-running the episodes; `test_p3_end_to_end.py` runs the scaling script
and the checker for real on tiny datasets.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import pytest

from benchtop_grade.documents import load_results, load_rubric
from benchtop_grade.scoring import evaluate_grade
from benchtop_grade.submission import read_submission
from benchtop_grade.verify import static_findings
from benchtop_lab.scaling import PRACTICE_EPISODES, parse_predictions, read_record
from benchtop_lab.scaling.plot import scaling_svg

PROJECT: Final = Path(__file__).resolve().parents[1]
REFERENCE: Final = PROJECT / "reference"
RUBRIC: Final = PROJECT / "rubric.yaml"
SOLUTION: Final = PROJECT / "solution" / "reflections.md"


def _json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _suite(results: dict[str, Any], policy: str, suite: str) -> dict[str, Any]:
    record = next(p for p in results["policies"] if p["id"] == policy)
    found: dict[str, Any] = next(s for s in record["suites"] if s["suite_id"] == suite)
    return found


def test_the_recorded_grade_stands_with_the_current_grader_and_rubric() -> None:
    """Same rubric file, same seeds, same task versions, and every metric criterion re-evaluates the same."""
    results = load_results(REFERENCE / "results.json")
    assert static_findings(results, load_rubric(RUBRIC), RUBRIC) == []
    assert results.grade.level == "distinction"
    assert results.official
    assert all(criterion.met for criterion in results.grade.criteria)


def test_the_solution_hand_in_earns_distinction_with_every_criterion_met(tmp_path: Path) -> None:
    """The reference policies' exam results, the solution's reflections and the scaling files: Distinction."""
    (tmp_path / "outputs").mkdir()
    shutil.copy(SOLUTION, tmp_path / "reflections.md")
    shutil.copy(REFERENCE / "scaling.json", tmp_path / "outputs" / "scaling.json")
    shutil.copy(REFERENCE / "scaling.svg", tmp_path / "outputs" / "scaling.svg")
    rubric = load_rubric(RUBRIC)
    measured = {key: float(value) for key, value in _json(REFERENCE / "checks.json").items()}
    submission = replace(read_submission(tmp_path, rubric, read_checks_file=False), checks=measured)
    grade = evaluate_grade(rubric, load_results(REFERENCE / "results.json").policies, submission)
    assert grade.level == "distinction"
    assert [result.detail for result in grade.criteria if not result.met] == []


def test_without_the_explanation_the_same_hand_in_earns_merit(tmp_path: Path) -> None:
    """Adversarial: Distinction is the written explanation and nothing else."""
    text = SOLUTION.read_text(encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "reflections.md").write_text(text[: text.index("## scaling_explanation")], encoding="utf-8")
    shutil.copy(REFERENCE / "scaling.json", tmp_path / "outputs" / "scaling.json")
    shutil.copy(REFERENCE / "scaling.svg", tmp_path / "outputs" / "scaling.svg")
    rubric = load_rubric(RUBRIC)
    measured = {key: float(value) for key, value in _json(REFERENCE / "checks.json").items()}
    submission = replace(read_submission(tmp_path, rubric, read_checks_file=False), checks=measured)
    grade = evaluate_grade(rubric, load_results(REFERENCE / "results.json").policies, submission)
    assert grade.level == "merit"


def test_the_measured_checks_count_every_size_of_the_scaling_record() -> None:
    record = read_record(REFERENCE / "scaling.json")
    assert record is not None
    sizes = [run.demonstrations for run in record.runs]
    assert sizes == [25, 50, 100]
    assert _json(REFERENCE / "checks.json") == {"scaling_predicted": 3, "scaling_sizes": 3}
    for run in record.runs:  # the checker compares with the grade's own time, as here
        graded = load_results(REFERENCE / "scaling" / f"grade-{run.demonstrations}" / "results.json")
        assert run.predicted_at_utc is not None
        assert run.predicted_at_utc < graded.created_at_utc == run.graded_at_utc


def test_the_record_holds_the_solution_predictions_and_the_recorded_practice_grades() -> None:
    record = read_record(REFERENCE / "scaling.json")
    assert record is not None
    predictions = parse_predictions(SOLUTION.read_text(encoding="utf-8"), episodes=PRACTICE_EPISODES)
    for run in record.runs:
        assert run.prediction == predictions[run.demonstrations]
        grade = _json(REFERENCE / "scaling" / f"grade-{run.demonstrations}" / "results.json")
        practice = _suite(grade, "mlp", "practice")
        assert (practice["successes"], practice["n"]) == (run.successes, run.episodes) == (run.successes, 30)
        assert grade["policies"][0]["ref"].startswith(f"outputs/scaling/mlp-{run.demonstrations}/")
        assert (run.low, run.high) == pytest.approx((practice["lb95"], practice["ub95"]))


def test_the_reference_plot_is_drawn_from_the_reference_record() -> None:
    """`reference/scaling.svg` is what the scaling script draws from `scaling.json` now, not an old plot."""
    record = read_record(REFERENCE / "scaling.json")
    assert record is not None
    assert (REFERENCE / "scaling.svg").read_text(encoding="utf-8") == scaling_svg(record)


def test_the_recorded_terminal_output_is_the_recorded_grade() -> None:
    """`grade.txt` is the output of the command that wrote `results.json` (README), not an older run."""
    text = (REFERENCE / "grade.txt").read_text(encoding="utf-8")
    results = _json(REFERENCE / "results.json")
    for policy, suite in [("mlp", "nominal"), ("mlp", "practice"), ("act", "nominal"), ("act", "practice")]:
        record = _suite(results, policy, suite)
        row = rf"^{policy}\s+{suite}\s+{record['successes']}/{record['n']}\s"
        assert re.search(row, text, re.MULTILINE), (policy, suite)
    assert "Grade: ✓ Distinction" in text
    assert not re.search(r"[ \t]$", text, re.MULTILINE), "trailing spaces are removed"
    assert "✕ not met" not in text


def test_chapter_7_quotes_the_reference_scaling_run() -> None:
    record = read_record(REFERENCE / "scaling.json")
    assert record is not None
    chapter = (PROJECT / "lesson" / "07-scaling-experiment.md").read_text(encoding="utf-8")
    for run in record.runs:
        row = (
            f"| {run.demonstrations} | {run.prediction} | {run.successes} | [{run.low:.2f}, {run.high:.2f}] |"
        )
        assert row in chapter
    for line in ("Prediction read from reflections.md: 3 of 30.", "Dry run: nothing was run or written."):
        assert line in chapter
