# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3 end to end: the scaling experiment runs chapter 7's real commands; the checker counts what they left.

In a fresh project folder with the solution's reflections (its predictions moved to the tiny sizes used here),
`run_experiment` (what `starter/scaling.py` calls, here with a tiny recipe) records 1, 2 and 3 demonstrations
with `benchtop demo`, trains the chapter 2 MLP on each with `lerobot-train` for a few steps, and
practice-grades each checkpoint on all 30 practice seeds with `benchtop grade`. Then P3's checker, told the
tiny recipe, must count all three sizes as trained, graded and predicted, a second run must reuse
everything, and the hand-in, with the reference policies' recorded exam results, must earn Distinction.
Under chapter 2's recipe, which the rubric grades, the same tiny runs count for nothing. Only the recipe and
the sizes differ from the lesson; the reference run of the real recipe is recorded in `reference/`
(`test_p3_reference.py`).
"""

from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from benchtop_grade.documents import load_results, load_rubric
from benchtop_grade.scoring import evaluate_grade
from benchtop_grade.submission import read_submission
from benchtop_lab.checkers.p3_first_policy import measure
from benchtop_lab.scaling import PLOT, RECORD, Recipe, run_experiment

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]
SIZES: Final = (1, 2, 3)
TINY: Final = Recipe(steps=20, batch_size=8, num_workers=0, threads=1, grade_workers=2)
"""Chapter 2's recipe for 20 steps of 8 samples: the commands and files are the lesson's, not the policy."""


def _reflections() -> str:
    """The solution's reflections with one prediction line per tiny size instead of 25, 50 and 100."""
    text = (PROJECT / "solution" / "reflections.md").read_text(encoding="utf-8")
    lines = re.findall(r"^- \d+ demonstrations: \d+ of 30$", text, re.MULTILINE)
    assert len(lines) == len(SIZES)
    for line, size in zip(lines, SIZES, strict=True):
        text = text.replace(line, f"- {size} demonstrations: 0 of 30", 1)
    return text


@pytest.fixture(scope="module")
def experiment(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    project = tmp_path_factory.mktemp("e2e") / "p3_first_policy"
    project.mkdir()
    shutil.copy(PROJECT / "rubric.yaml", project / "rubric.yaml")
    (project / "reflections.md").write_text(_reflections(), encoding="utf-8")
    said: list[str] = []
    run_experiment(project, SIZES, recipe=TINY, baseline=None, say=said.append)
    return project, said


def test_every_size_is_recorded_trained_and_practice_graded(experiment: tuple[Path, list[str]]) -> None:
    project, said = experiment
    record = json.loads((project / RECORD).read_text(encoding="utf-8"))
    assert [run["demonstrations"] for run in record["runs"]] == list(SIZES)
    assert [run["episodes"] for run in record["runs"]] == [30, 30, 30]
    assert [run["prediction"] for run in record["runs"]] == [0, 0, 0]
    assert [run["steps"] for run in record["runs"]] == [20, 20, 20]
    for size in SIZES:
        assert f"$ uv run benchtop demo pick_place --cameras none --episodes {size}" in "\n".join(said)
        info = json.loads((project / f"outputs/scaling/demos-{size}/meta/info.json").read_text("utf-8"))
        assert info["total_episodes"] == size
        assert (project / f"outputs/scaling/mlp-{size}/checkpoints/last/pretrained_model").is_dir()
        assert (project / f"outputs/scaling/grade-{size}/results.json").is_file()
    svg = (project / PLOT).read_text(encoding="utf-8")
    root = ET.fromstring(svg)  # noqa: S314  (our own output)
    assert root.get("role") == "img"


def test_the_checker_counts_every_size_as_graded_and_predicted(experiment: tuple[Path, list[str]]) -> None:
    project, _ = experiment
    measured = measure(project, project, recipe=TINY)
    assert measured.values == {"scaling_sizes": 3, "scaling_predicted": 3}


def test_the_grader_counts_no_size_trained_short_of_chapter_2s_recipe(
    experiment: tuple[Path, list[str]],
) -> None:
    """Adversarial: the same files under the real rubric's recipe (20,000 steps of 256) count for nothing."""
    project, _ = experiment
    measured = measure(project, project)
    assert measured.values == {"scaling_sizes": 0, "scaling_predicted": 0}
    assert "trained for 20 steps of 8, not chapter 2's" in measured.notes["scaling_sizes"]


def test_a_second_run_reuses_every_finished_size(experiment: tuple[Path, list[str]]) -> None:
    project, _ = experiment
    said: list[str] = []
    run_experiment(project, SIZES, recipe=TINY, baseline=None, say=said.append)
    assert not [line for line in said if line.startswith("$ ")]
    assert sum(line.startswith("Already graded:") for line in said) == len(SIZES)


def test_the_hand_in_with_the_reference_exam_results_earns_distinction(
    experiment: tuple[Path, list[str]],
) -> None:
    project, _ = experiment
    rubric = load_rubric(project / "rubric.yaml")
    submission = read_submission(project, rubric, read_checks_file=False)
    submission = replace(submission, checks=measure(project, project, recipe=TINY).values)
    policies = load_results(PROJECT / "reference" / "results.json").policies
    grade = evaluate_grade(rubric, policies, submission)
    assert [result.detail for result in grade.criteria if not result.met] == []
    assert grade.level == "distinction"
