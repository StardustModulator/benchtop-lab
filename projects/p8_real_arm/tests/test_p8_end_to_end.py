# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P8 end to end: `benchtop grade` measures a complete hand-in with P8's checker and awards Distinction.

No SO-101 is available (D5), so the files an arm would produce are the synthetic ones of `p8_hand_ins`, in the
formats Benchtop's tools write; the reflections are the solution's. The grade runs as a learner runs it, in a
subprocess, and the report card must show every criterion met. The starter's reflections are graded too:
they are a template, so they must earn nothing beyond Pass.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import p8_hand_ins as p8
import pytest

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]


def _grade(hand_in: Path, out: Path) -> dict[str, object]:
    env = dict(os.environ, NO_COLOR="1", COLUMNS="120", HF_HUB_OFFLINE="1")
    env.pop("FORCE_COLOR", None)
    command = [sys.executable, "-m", "benchtop_lab", "grade", str(PROJECT), "--submission", str(hand_in)]
    result = subprocess.run(
        [*command, "--out", str(out)], env=env, capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    data: dict[str, object] = json.loads((out / "results.json").read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One complete hand-in for both tests (copy it before changing anything)."""
    return p8.build(tmp_path_factory.mktemp("p8-e2e") / "hand-in")


def test_the_solution_hand_in_earns_distinction_with_every_criterion_met(built: Path, tmp_path: Path) -> None:
    hand_in = Path(shutil.copytree(built, tmp_path / "hand-in"))
    results = _grade(hand_in, tmp_path / "run")
    grade = results["grade"]
    assert isinstance(grade, dict)
    assert grade["level"] == "distinction"
    unmet = [entry["criterion"] for entry in grade["criteria"] if not entry["met"]]
    assert unmet == []
    measured = json.loads((tmp_path / "run" / "checks.json").read_text(encoding="utf-8"))
    assert measured["real_success_lb95"] == pytest.approx(0.4810, abs=1e-4)
    assert measured["sim_grade_nominal"] == 1


def test_the_starter_reflections_earn_no_more_than_pass(built: Path, tmp_path: Path) -> None:
    hand_in = Path(shutil.copytree(built, tmp_path / "hand-in"))
    shutil.copy(PROJECT / "starter" / "reflections.md", hand_in / "reflections.md")
    grade = _grade(hand_in, tmp_path / "run")["grade"]
    assert isinstance(grade, dict)
    assert grade["level"] == "pass", "a template's comments are not answers"
