# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6 end to end, without a GPU: the real grader on a hand-in folder built as the notebook builds it.

No fine-tuned SmolVLA exists to grade (ADR-051), and the P6 notebook's own dry run, which trains and grades an
untrained SmolVLA through `benchtop_lab.notebooks.official`, needs LeRobot's `smolvla` extra and the Hub (CI's
*Notebooks* job). So this test grades the same hand-in with the `sort` scripted expert standing in for the
policy: `prepare_official_grade` fills the folder from `rubric.yaml` and the solution's reflections, and
`benchtop grade` runs the notebook's command on the first 26 exam seeds per suite (the first to name every
colour). The only change to the rubric is the stand-in's inputs: it steers by the object poses
(`environment_state`) instead of the cameras, which also keeps the test quick; every criterion, suite and
reflection is the project's. A policy that meets every bar must earn Distinction with the model answer, and
the empty starter template must stop at Pass.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

from benchtop_lab.notebooks import get_recipe, plan_run
from benchtop_lab.notebooks.official import plan_official_grade, prepare_official_grade

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]
EPISODES: Final = 26
"""Exam seeds per suite: the 26th is the first to name yellow, so every colour is named (P6 exam seeds)."""


class HandIn:
    """A graded hand-in folder and the command that grades it again."""

    def __init__(self, tmp_path: Path, reflections: str) -> None:
        plan = plan_run(
            get_recipe("p6_smolvla"), tmp_path / "run", device="cpu", precision="no", dry_run=False
        )
        plan.checkpoint.mkdir(parents=True)
        (plan.checkpoint / "config.json").write_text("{}", encoding="utf-8")
        self.official = plan_official_grade(plan, source=PROJECT, policy="smolvla")
        prepare_official_grade(self.official, plan, reflections=reflections)
        rubric = self.official.folder / "rubric.yaml"
        document = yaml.safe_load(rubric.read_text(encoding="utf-8"))
        assert document == yaml.safe_load((PROJECT / "rubric.yaml").read_text(encoding="utf-8"))
        assert document["policy_inputs"] == ["state", "front", "wrist", "language"]
        document["policy_inputs"] = ["state", "environment_state", "language"]
        rubric.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        command = list(self.official.command)
        command[command.index("--policy") + 1] = "smolvla=expert"  # the stand-in, not the empty checkpoint
        self.command = [*command, "--episodes", str(EPISODES), "--no-videos", "--workers", "2"]

    def grade(self) -> dict[str, Any]:
        """Run the grade (a second run reuses every episode and only scores again) and read its results."""
        done = subprocess.run(
            [sys.executable, *self.command], capture_output=True, text=True, timeout=1800, check=False
        )
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        results: dict[str, Any] = json.loads(
            (self.official.report / "results.json").read_text(encoding="utf-8")
        )
        return results


@pytest.fixture(scope="module")
def hand_in(tmp_path_factory: pytest.TempPathFactory) -> HandIn:
    text = (PROJECT / "solution" / "reflections.md").read_text(encoding="utf-8")
    return HandIn(tmp_path_factory.mktemp("solution"), text)


@pytest.fixture(scope="module")
def model_answer(hand_in: HandIn) -> dict[str, Any]:
    return hand_in.grade()


def test_the_model_answer_with_a_policy_meeting_every_bar_earns_distinction(
    model_answer: dict[str, Any],
) -> None:
    grade = model_answer["grade"]
    assert [c["met"] for c in grade["criteria"]] == [True] * 6, grade["criteria"]
    assert grade["level"] == "distinction"
    assert model_answer["official"] is False, "a few seeds per suite is practice, never the official grade"


def test_both_suites_name_every_colour_on_the_exam_seeds(model_answer: dict[str, Any]) -> None:
    (policy,) = model_answer["policies"]
    suites = {s["suite_id"]: s for s in policy["suites"]}
    assert set(suites) == {"nominal", "held_out"}
    for suite in suites.values():
        assert suite["split"] == "exam"
        assert suite["n"] == EPISODES
        assert {e["named_object"] for e in suite["episodes"]} == {"red", "green", "blue", "yellow"}
    assert [e["seed"] for e in suites["nominal"]["episodes"]] == [
        e["seed"] for e in suites["held_out"]["episodes"]
    ]


def test_the_empty_starter_template_stops_at_pass(hand_in: HandIn, model_answer: dict[str, Any]) -> None:
    reflections = hand_in.official.folder / "reflections.md"
    kept = reflections.read_text(encoding="utf-8")
    reflections.write_text(
        (PROJECT / "starter" / "reflections.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    episodes = sorted((hand_in.official.report / "episodes").rglob("*.jsonl"))
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in episodes}
    try:
        results = hand_in.grade()
    finally:
        reflections.write_text(kept, encoding="utf-8")
    after = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in episodes}
    assert episodes
    assert after == before, "a second grade reuses every episode and only scores again"
    assert [e["seed"] for e in results["policies"][0]["suites"][0]["episodes"]] == [
        e["seed"] for e in model_answer["policies"][0]["suites"][0]["episodes"]
    ]
    grade = results["grade"]
    assert grade["level"] == "pass"
    unmet = [c for c in grade["criteria"] if not c["met"]]
    assert len(unmet) == 3, "the three reflections, and nothing the policy did"
