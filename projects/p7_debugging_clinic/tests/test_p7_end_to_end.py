# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P7 end to end: generate seed 0's cases, fix each with the solution, check the symptoms, grade the hand-in.

What runs for real: `benchtop clinic generate` (10 episodes a case, to keep the test short), the solution's
`fix_case.py` on all six cases, the doctor and the probes on every fixed copy, and `benchtop grade` in a
subprocess with the worked sheet and the solution's reflections and patch.

What is synthetic: the deployment records. No policy has been trained on the clinic's cases yet (ADR-070),
so the records of the fixed policies and the clean baselines are written in the harness's format with made-up
success counts, as P8's end-to-end test does for an arm it does not have. The harness itself runs in
`packages/benchtop-lab/tests/test_clinic_harness_deploy.py`; here, records of the scripted expert written by
the real harness are shown to earn nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_lab.clinic.harness import EVALUATION_EPISODES, evaluation_seeds
from benchtop_lab.clinic.models import DeployedPolicy, DeploymentRecord

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]
EPISODES: Final = 10
FIXES: Final = {
    "case-1": ["--fix", "leader-in-view"],
    "case-2": ["--fix", "wrong-fps"],
    "case-3": ["--fix", "mixed-strategies", "--drop", "1, 3, 7, 9"],  # probes.py --episodes, 10 episodes
    "case-4": ["--fix", "calibration-offset", "--joint", "elbow_flex", "--offset", "-15"],
    "case-5": ["--fix", "action-lag", "--lag", "6"],
    "case-6": ["--fix", "stale-stats"],
}
"""Seed 0's fixes, from the worked sheet (`reference/worked-sheet-seed0.yaml`) and chapter 4's table."""
WINS: Final = {
    "case-1": (31, 30),
    "case-2": (27, 30),
    "case-3": (24, 30),
    "case-4": (29, 31),
    "case-5": (30, 28),
}
"""Synthetic (fixed, clean) successes out of 50 for five cases; case-3's 48 % is 12 points short of 60 %."""


def _env() -> dict[str, str]:
    env = dict(os.environ, NO_COLOR="1", COLUMNS="120", HF_HUB_OFFLINE="1")
    env.pop("FORCE_COLOR", None)
    return env


def _run(*command: str, cwd: Path) -> str:
    result = subprocess.run(
        command, cwd=cwd, env=_env(), capture_output=True, text=True, timeout=900, check=False
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def _grade(hand_in: Path, out: Path) -> dict[str, object]:
    command = [sys.executable, "-m", "benchtop_lab", "grade", str(PROJECT), "--submission", str(hand_in)]
    _run(*command, "--out", str(out), cwd=hand_in)
    data: dict[str, object] = json.loads((out / "results.json").read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seed 0's cases, fixed with the solution, with the worked sheet, reflections and patch."""
    hand_in = tmp_path_factory.mktemp("p7-e2e") / "hand-in"
    outputs = hand_in / "outputs"
    outputs.mkdir(parents=True)
    python = sys.executable
    _run(python, "-m", "benchtop_lab", "clinic", "generate", "--seed", "0", "--episodes", str(EPISODES),
         "--out", str(outputs / "cases"), cwd=hand_in)  # fmt: skip
    for label, options in FIXES.items():
        script = str(PROJECT / "solution" / "fix_case.py")
        out = str(outputs / "fixes" / label)
        _run(python, script, str(outputs / "cases" / label), *options, "--out", out, cwd=hand_in)
    shutil.copy(PROJECT / "reference" / "worked-sheet-seed0.yaml", outputs / "diagnoses.yaml")
    shutil.copy(PROJECT / "solution" / "reflections.md", hand_in / "reflections.md")
    shutil.copy(PROJECT / "solution" / "new-case.patch", outputs / "new-case.patch")
    return hand_in


def _synthetic(hand_in: Path, label: str, wins: int, variant: str) -> None:
    """A deployment record in the harness's format with made-up outcomes (see the module docstring)."""
    case = json.loads((hand_in / "outputs" / "cases" / label / "case.json").read_text(encoding="utf-8"))
    sha = ("f" if variant == "case" else "c") * 64
    record = DeploymentRecord(
        label=label,
        seed=0,
        variant=variant,  # type: ignore[arg-type]
        deployment=case["deployment"],
        policy=DeployedPolicy(kind="checkpoint", ref=f"outputs/train/{label}/pretrained_model", sha256=sha),
        seeds=evaluation_seeds(EVALUATION_EPISODES),
        successes=tuple(index < wins for index in range(EVALUATION_EPISODES)),
        generator="synthetic (tests/test_p7_end_to_end.py)",
    )
    folder = (
        hand_in
        / "outputs"
        / ("fixes" if variant == "case" else "clean")
        / (label if variant == "case" else f"{label}-clean")
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "deployment.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")


def test_every_fix_removes_the_symptom_that_found_its_fault(built: Path) -> None:
    from benchtop_data import diagnose

    cases, fixes = built / "outputs" / "cases", built / "outputs" / "fixes"

    def status(root: Path, label: str, check: str) -> str:
        dataset = root / label / "dataset"
        reference = dataset / "meta" / "benchtop" / "calibration-reference.json"
        from benchtop_data import load_dataset

        report = diagnose(load_dataset(dataset, calibration_reference=reference), only=[check])
        (outcome,) = [c for c in report.checks if c.check_id == check]
        return str(outcome.status.value if hasattr(outcome.status, "value") else outcome.status)

    for label, check in (("case-4", "D17"), ("case-5", "D6"), ("case-6", "D16")):
        assert status(cases, label, check) != "passed", (label, check)
        assert status(fixes, label, check) == "passed", (label, check)

    def environment(root: Path, label: str) -> list[npt.NDArray[np.float64]]:
        from benchtop_data import load_dataset

        dataset = load_dataset(root / label / "dataset")
        return [e.values["observation.environment_state"] for e in dataset.episodes]

    assert max(float(np.ptp(env[:, 14:17], axis=0).max()) for env in environment(cases, "case-1")) > 0.05
    assert max(float(np.ptp(env[:, 14:17], axis=0).max()) for env in environment(fixes, "case-1")) == 0.0
    frames = {r: [len(e) for e in environment(r, "case-2")] for r in (cases, fixes)}
    assert all(after == 2 * before - 1 for before, after in zip(frames[cases], frames[fixes], strict=True))
    assert len(environment(fixes, "case-3")) == EPISODES - 4


def test_the_solution_hand_in_earns_distinction_with_every_criterion_met(built: Path, tmp_path: Path) -> None:
    hand_in = Path(shutil.copytree(built, tmp_path / "hand-in"))
    for label, (fixed, clean) in WINS.items():
        _synthetic(hand_in, label, fixed, "case")
        _synthetic(hand_in, label, clean, "clean")
    results = _grade(hand_in, tmp_path / "run")
    grade = results["grade"]
    assert isinstance(grade, dict)
    unmet = [entry["criterion"] for entry in grade["criteria"] if not entry["met"]]
    assert unmet == []
    assert grade["level"] == "distinction"
    measured = json.loads((tmp_path / "run" / "checks.json").read_text(encoding="utf-8"))
    assert measured["diagnoses_correct"] == 6
    assert measured["fixes_restored"] == 4  # case-3 is 12 points short; case-6 was not deployed


def test_records_of_the_scripted_expert_earn_no_merit(built: Path, tmp_path: Path) -> None:
    hand_in = Path(shutil.copytree(built, tmp_path / "hand-in"))
    shutil.copytree(hand_in / "outputs" / "cases" / "case-6", hand_in / "outputs" / "clean" / "case-6-clean")
    clean_case = hand_in / "outputs" / "clean" / "case-6-clean" / "case.json"
    clean_case.write_text(
        clean_case.read_text(encoding="utf-8").replace('"case"', '"clean"'), encoding="utf-8"
    )
    for folder in (hand_in / "outputs" / "fixes" / "case-6", hand_in / "outputs" / "clean" / "case-6-clean"):
        _run(sys.executable, "-m", "benchtop_lab", "clinic", "deploy", str(folder), "--policy", "expert",
             cwd=hand_in)  # fmt: skip
    results = _grade(hand_in, tmp_path / "run")
    grade = results["grade"]
    assert isinstance(grade, dict)
    assert grade["level"] == "pass"
    measured = json.loads((tmp_path / "run" / "checks.json").read_text(encoding="utf-8"))
    assert measured["fixes_restored"] == 0
    report = (tmp_path / "run" / "results.json").read_text(encoding="utf-8")
    assert "the scripted expert, not a trained policy" in report


def test_the_starter_reflections_earn_no_more_than_pass(built: Path, tmp_path: Path) -> None:
    hand_in = Path(shutil.copytree(built, tmp_path / "hand-in"))
    for label, (fixed, clean) in WINS.items():
        _synthetic(hand_in, label, fixed, "case")
        _synthetic(hand_in, label, clean, "clean")
    shutil.copy(PROJECT / "starter" / "reflections.md", hand_in / "reflections.md")
    grade = _grade(hand_in, tmp_path / "run")["grade"]
    assert isinstance(grade, dict)
    assert grade["level"] == "pass", "a template's comments are not answers"
