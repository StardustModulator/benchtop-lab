# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2 end to end: do the project as the lesson says, hand in the reference solution, and earn Distinction.

Every deliverable is made by the lesson's own commands, in a fresh hand-in folder:

1. 100 expert episodes of `pick_place` with `benchtop demo --cameras none` (chapter 1), and the doctor's
   report on them (chapter 6);
2. ten teleoperated episodes with a pause before every third one (`benchtop teleop --keys-from` a key script
   from `pick_place_key_script`, as chapter 3's reference run), then `solution/trim.py` (chapter 5);
3. the exam dataset (`python -m benchtop_lab.checkers.p2_exam`), the doctor's report on it, and
   `solution/diagnose.py`'s answer (chapter 7);
4. `solution/reflections.md`;

then `benchtop grade` measures the hand-in with P2's checker and must award Distinction with every criterion
met. State-only throughout (ADR-058), so it needs no rendering.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, PickPlaceTask
from benchtop_sim.teleop.script import pick_place_key_script

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]
TELEOP_EPISODES: Final = 10


def _env() -> dict[str, str]:
    env = dict(os.environ, NO_COLOR="1", COLUMNS="200", HF_HUB_OFFLINE="1")
    env.pop("DISPLAY", None)
    return env


def _run(argv: Sequence[str], cwd: Path, *, ok: tuple[int, ...] = (0,), timeout: float = 900) -> str:
    done = subprocess.run(
        list(argv), cwd=cwd, env=_env(), capture_output=True, text=True, timeout=timeout, check=False
    )
    output = done.stdout + done.stderr
    assert done.returncode in ok, f"{' '.join(argv)} exited {done.returncode}:\n{output[-3000:]}"
    return output


def test_the_solution_earns_distinction(tmp_path: Path) -> None:
    hand_in = tmp_path / "hand-in"
    outputs = hand_in / "outputs"
    outputs.mkdir(parents=True)
    benchtop = [sys.executable, "-m", "benchtop_lab"]

    expert = "outputs/pick_place-expert"
    _run(
        [*benchtop, "demo", "pick_place", "--episodes", "100", "--cameras", "none", "--out", expert], hand_in
    )
    _run([*benchtop, "data", "check", expert, "--out", "outputs/pick_place-expert-doctor"], hand_in)

    env = BenchtopEnv(PickPlaceTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        keys = pick_place_key_script(env, TELEOP_EPISODES, pause_every=3)
    finally:
        env.close()
    (outputs / "keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    teleop = [*benchtop, "teleop", "pick_place", "--episodes", str(TELEOP_EPISODES), "--cameras", "none"]
    untrimmed = "outputs/pick_place-teleop-untrimmed"
    _run([*teleop, "--keys-from", "outputs/keys.txt", "--out", untrimmed], hand_in)
    before = _run([*benchtop, "data", "check", untrimmed], hand_in)
    assert "D4 · Idle frames at the start of episodes" in before  # the pauses are there to trim

    shutil.copy(PROJECT / "solution" / "trim.py", outputs / "trim.py")
    trimmed = _run([sys.executable, "outputs/trim.py", untrimmed, "outputs/pick_place-teleop"], hand_in)
    assert "Trimmed " in trimmed

    shutil.copy(PROJECT / "exam.yaml", hand_in / "exam.yaml")  # the hand-in folder is the project folder
    written = _run([sys.executable, "-m", "benchtop_lab.checkers.p2_exam"], hand_in)
    # Only the "Next:" line: stderr follows stdout in `written`, and LeRobot may log a warning there (on CI,
    # torchcodec's "cannot decode videos"), which must not become extra arguments.
    check = written.split("Next: uv run ", 1)[1].splitlines()[0].split()
    _run([sys.executable, "-m", "benchtop_lab", *check[1:]], hand_in, ok=(0, 1))
    diagnosis = _run(
        [sys.executable, str(PROJECT / "solution" / "diagnose.py"), "outputs/exam-doctor/doctor-report.json"],
        hand_in,
    )
    (outputs / "diagnosis.yaml").write_text(diagnosis, encoding="utf-8")
    shutil.copy(PROJECT / "solution" / "reflections.md", hand_in / "reflections.md")

    run = tmp_path / "run"
    graded = _run(
        [*benchtop, "grade", str(PROJECT), "--submission", str(hand_in), "--out", str(run)], tmp_path
    )
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    unmet = [c["detail"] for c in results["grade"]["criteria"] if not c["met"]]
    assert results["grade"]["level"] == "distinction", f"{unmet}\n{graded[-3000:]}"
    assert unmet == []
    assert results["policies"] == []
    checks = json.loads((run / "checks.json").read_text(encoding="utf-8"))
    assert checks["dataset_episodes"] == 100
    assert checks["doctor_errors"] == 0
    assert checks["doctor_score"] >= 90
    assert checks["workspace_coverage"] >= 0.8
    assert (checks["diagnosis_correct"], checks["diagnosis_wrong"]) == (3, 0)
    assert checks["teleop_episodes"] == TELEOP_EPISODES
    assert checks["teleop_errors"] == 0
    assert checks["teleop_score"] >= 90
    assert checks["teleop_idle_episodes"] == 0
    assert "Grade: ✓ Distinction" in graded
    assert (run / "report.html").is_file()
