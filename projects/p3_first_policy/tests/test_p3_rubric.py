# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's rubric.yaml grades what PLAN §5.3 and ADR-048/053 say, against the measured evidence.

The Pass bar is the calibrated `p3_first_policy.cpu_policy_nominal` threshold of
`baselines/calibration/thresholds.json`; these tests replay the recorded exam counts of the reference and the
known-bad recipes through the rubric's own criterion, so the rubric, the table and the evidence cannot drift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchtop_core.stats import wilson_interval
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import (
    ArtifactCriterion,
    CheckCriterion,
    ComparisonArtifact,
    EpisodeRecord,
    MetricCriterion,
    PolicyRecord,
    ReflectionCriterion,
    Rubric,
    StageCount,
    SuiteResult,
)
from benchtop_grade.scoring import Submission, evaluate_criterion

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
CALIBRATION = ROOT / "baselines" / "calibration"


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _criteria(rubric: Rubric, level: str) -> list[object]:
    return [criterion for lvl, criterion in rubric.grades.by_level() if lvl == level]


def _threshold(threshold_id: str) -> dict[str, Any]:
    table = json.loads((CALIBRATION / "thresholds.json").read_text(encoding="utf-8"))
    return next(t for t in table["projects"]["p3_first_policy"] if t["id"] == threshold_id)


def _evidence(file: str, run: str) -> dict[str, Any]:
    data = json.loads((CALIBRATION / file).read_text(encoding="utf-8"))
    suite: dict[str, Any] = data["runs"][run]["policies"]["policy"]["suites"]["nominal"]
    return suite


def _record(name: str, successes: int, n: int = 100) -> PolicyRecord:
    episodes = [
        EpisodeRecord(
            seed=i,
            success=i < successes,
            stage_reached="release" if i < successes else "reach",
            failure_category=None if i < successes else "missed_grasp",
            steps=260,
        )
        for i in range(n)
    ]
    interval = wilson_interval(successes, n)
    suite = SuiteResult(
        suite_id="nominal",
        task="pick_place",
        split="exam",
        n=n,
        successes=successes,
        rate=successes / n,
        lb95=interval.low,
        ub95=interval.high,
        stage_funnel=[StageCount(stage="reach", entered=n), StageCount(stage="release", entered=successes)],
        taxonomy_counts={"missed_grasp": n - successes} if successes < n else {},
        episodes=episodes,
    )
    return PolicyRecord(id=name, kind="callable", ref=f"tests:{name}", suites=[suite])


def test_the_rubric_names_this_folder_and_grades_two_state_policies(rubric: Rubric) -> None:
    assert rubric.project == PROJECT.name == "p3_first_policy"
    assert rubric.task == "pick_place"
    assert rubric.policies == ["mlp", "act"]
    assert rubric.policy_inputs == ["state", "environment_state"]
    suites = {suite.id: (suite.split, suite.episodes, suite.perturbation) for suite in rubric.suites}
    assert suites == {"nominal": ("exam", 100, None), "practice": ("val", 30, None)}


def test_the_exam_seeds_are_the_ones_the_bar_was_measured_on(rubric: Rubric) -> None:
    measured = yaml.safe_load((CALIBRATION / "rubrics" / "p3-exam100.yaml").read_text(encoding="utf-8"))
    assert rubric.salt == (measured.get("exam_salt") or measured["project"])
    assert rubric.suite("nominal").episodes == measured["suites"][0]["episodes"]


def test_pass_is_the_calibrated_bar_on_the_better_of_the_two_policies(rubric: Rubric) -> None:
    (criterion,) = _criteria(rubric, "pass")
    assert isinstance(criterion, MetricCriterion)
    bar = _threshold("cpu_policy_nominal")
    assert bar["status"] == "calibrated"
    assert (criterion.metric, criterion.op, criterion.value) == ("success_lb95", bar["op"], bar["value"])
    assert criterion.suite == "nominal"
    assert criterion.policies == ["mlp", "act"]
    assert criterion.aggregate == "max"


def _passes(rubric: Rubric, mlp: int, act: int | None) -> bool:
    (criterion,) = _criteria(rubric, "pass")
    assert isinstance(criterion, MetricCriterion)
    graded = [_record("mlp", mlp)] + ([] if act is None else [_record("act", act)])
    return evaluate_criterion("pass", criterion, rubric, graded, Submission()).met


def test_the_reference_passes_and_the_known_bad_recipes_fail(rubric: Rubric) -> None:
    reference = _evidence("p3-exam.json", "r5_mlp_abs_c30_dart10")["successes"]
    act = _evidence("p3-exam.json", "act_rel_a1")["successes"]
    assert (reference, act) == (54, 9)
    assert _passes(rubric, reference, act)
    for known_bad in ("mlp_m3", "r6_mlp_abs_c30_1000"):
        # Adversarial: clean demonstrations (400: 19/100, 1,000: 35/100) with the best CPU ACT do not pass.
        assert not _passes(rubric, _evidence("p3-exam.json", known_bad)["successes"], act), known_bad


def test_the_bar_sits_between_38_and_39_successes(rubric: Rubric) -> None:
    assert _passes(rubric, 39, 0)
    assert _passes(rubric, 0, 39)  # whichever policy is the better one
    assert not _passes(rubric, 38, 38)
    assert not _passes(rubric, 100, None)  # both policies must be graded


def test_merit_compares_the_policies_and_needs_the_scaling_experiment(rubric: Rubric) -> None:
    merit = _criteria(rubric, "merit")
    assert {c.artifact for c in merit if isinstance(c, ArtifactCriterion)} == {
        "comparison",
        "scaling_plot",
        "scaling_results",
    }
    comparison = next(a for a in rubric.artifacts if a.id == "comparison")
    assert isinstance(comparison, ComparisonArtifact)
    assert (comparison.policies, comparison.suites) == (("mlp", "act"), ["nominal"])
    assert {(c.check, c.op, c.value) for c in merit if isinstance(c, CheckCriterion)} == {
        ("scaling_sizes", ">=", 3),
        ("scaling_predicted", ">=", 3),
    }
    assert {(c.reflection, c.min_words) for c in merit if isinstance(c, ReflectionCriterion)} == {
        ("scaling_prediction", 40),
        ("exam_comparison", 80),
    }
    assert not [c for c in merit if isinstance(c, MetricCriterion)]  # no success bar beyond Pass on a CPU


def test_distinction_is_the_written_explanation(rubric: Rubric) -> None:
    distinction = _criteria(rubric, "distinction")
    assert len(distinction) == 1
    (criterion,) = distinction
    assert isinstance(criterion, ReflectionCriterion)
    assert (criterion.reflection, criterion.min_words) == ("scaling_explanation", 200)


def test_every_file_artifact_lives_in_the_ignored_outputs_folder(rubric: Rubric) -> None:
    for artifact in rubric.artifacts:
        if isinstance(artifact, ComparisonArtifact):
            continue
        assert artifact.path.startswith("outputs/"), artifact.id
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"/projects/*/outputs/", "/projects/*/reflections.md", "/projects/*/checks.json"} <= set(ignored)


def test_the_hand_in_chapter_names_every_artifact_check_and_reflection(rubric: Rubric) -> None:
    hand_in = (PROJECT / "lesson" / "08-hand-in.md").read_text(encoding="utf-8")
    flat = " ".join(hand_in.replace("> ", "").split())
    for artifact in rubric.artifacts:
        if not isinstance(artifact, ComparisonArtifact):
            assert artifact.path in hand_in, artifact.id
    for check in rubric.checks:
        assert f"`{check.id}`" in hand_in, check.id
    for reflection in rubric.reflections:
        assert f"## {reflection.id}" in hand_in, reflection.id
        assert " ".join(reflection.prompt.split()) in flat, reflection.id
