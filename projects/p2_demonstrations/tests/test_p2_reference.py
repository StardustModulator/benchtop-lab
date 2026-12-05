# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The reference runs behind the P2 lesson's numbers, re-recorded and compared with `reference/runs.json`.

Chapters 1–6 quote two real recordings: the scripted expert's 100 `pick_place` episodes and ten teleoperated
ones driven by a key script that imitates a person (`benchtop_sim.teleop.script.pick_place_key_script`, with
a pause after Enter on every third seed). Both are deterministic, so this test records them again with the
lesson's commands (state-only) and checks every quoted number against the committed record, and the record
against the lesson's text. Set `BENCHTOP_UPDATE_REFERENCE=1` to rewrite the record after a deliberate change.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from benchtop_data import diagnose
from benchtop_data.checks.workspace import start_positions
from benchtop_data.config import DoctorConfig
from benchtop_data.coverage import grid_coverage
from benchtop_data.dataset import load_dataset
from benchtop_lab.cli import app
from benchtop_lab.data.workspace import recorded_area
from benchtop_sim import BenchtopEnv, EnvConfig, PickPlaceTask
from benchtop_sim.teleop.script import pick_place_key_script

PROJECT = Path(__file__).resolve().parents[1]
RECORD = PROJECT / "reference" / "runs.json"
LESSON = PROJECT / "lesson"
runner = CliRunner()

pytestmark = pytest.mark.slow


def _coverage(root: Path, first: int | None = None) -> dict[str, Any]:
    recorded = recorded_area(root)
    positions = start_positions(load_dataset(root))
    assert recorded is not None and recorded.area is not None and positions is not None
    _, cube = positions.points("cube")
    settings = DoctorConfig().coverage
    grid = grid_coverage(
        cube[:first], recorded.area, rows=settings.rows, cols=settings.cols, margin=settings.margin_m
    )
    return {"counts": grid.counts.tolist(), "occupied": grid.occupied, "cells": grid.cells}


def _doctor(root: Path) -> dict[str, Any]:
    report = diagnose(load_dataset(root))
    findings = {f.check_id: list(f.episodes) for f in report.findings if f.severity.value != "info"}
    errors = sum(1 for f in report.findings if f.severity.value == "error")
    return {"score": report.score, "errors": errors, "findings": findings}


def _record(tmp_path: Path) -> dict[str, Any]:
    expert = tmp_path / "pick_place-expert"
    result = runner.invoke(
        app, ["demo", "pick_place", "--episodes", "100", "--cameras", "none", "--out", str(expert)]
    )
    assert result.exit_code == 0, result.output
    expert_log = json.loads((expert / "meta" / "benchtop" / "recording.json").read_text(encoding="utf-8"))
    lengths = Counter(int(ep["frames"]) for ep in expert_log["episodes"])

    env = BenchtopEnv(PickPlaceTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        keys = pick_place_key_script(env, 10, pause_every=3)
    finally:
        env.close()
    script = tmp_path / "pick_place-keys.txt"
    script.write_text("\n".join(keys) + "\n", encoding="utf-8")
    teleop = tmp_path / "pick_place-teleop"
    args = ["teleop", "pick_place", "--episodes", "10", "--cameras", "none", "--keys-from", str(script)]
    result = runner.invoke(app, [*args, "--out", str(teleop)], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    log = json.loads((teleop / "meta" / "benchtop" / "recording.json").read_text(encoding="utf-8"))
    attempts = sorted(
        [{"seed": ep["seed"], "kept": True, "frames": ep["frames"]} for ep in log["episodes"]]
        + [
            {
                "seed": ep["seed"],
                "kept": False,
                "frames": ep["frames"],
                "stage_reached": ep["metrics"]["stage_reached"],
            }
            for ep in log["discarded"]
        ],
        key=lambda attempt: attempt["seed"],
    )
    return {
        "version": 1,
        "description": (
            "P2 lesson reference runs (S45): `benchtop demo pick_place --episodes 100 --cameras none` and "
            "`benchtop teleop pick_place --episodes 10 --cameras none --keys-from` a key script from "
            "pick_place_key_script(env, 10, pause_every=3); re-recorded by tests/test_p2_reference.py."
        ),
        "expert": {
            "episodes": len(expert_log["episodes"]),
            "frames": sum(lengths.elements()),
            "lengths": {str(k): v for k, v in sorted(lengths.items())},
            "doctor": _doctor(expert),
            "coverage": {str(n): _coverage(expert, n) for n in (3, 25, 100)},
        },
        "teleop": {
            "script_lines": len(keys),
            "attempts": attempts,
            "frames": sum(int(ep["frames"]) for ep in log["episodes"]),
            "doctor": _doctor(teleop),
            "coverage": _coverage(teleop),
        },
    }


def test_the_reference_runs_reproduce_the_record(tmp_path: Path) -> None:
    measured = _record(tmp_path)
    if os.environ.get("BENCHTOP_UPDATE_REFERENCE") == "1":
        RECORD.parent.mkdir(exist_ok=True)
        RECORD.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    assert measured == json.loads(RECORD.read_text(encoding="utf-8"))


def test_the_lesson_quotes_the_record() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    expert, teleop = record["expert"], record["teleop"]
    chapter1 = (LESSON / "01-demonstrations-from-the-expert.md").read_text(encoding="utf-8")
    assert f"Saved 100 episodes ({expert['frames']:,} frames)" in chapter1
    assert (
        f"# {{{', '.join(f'{k}: {v}' for k, v in sorted(expert['lengths'].items(), reverse=True))}}}"
        in chapter1
    )
    assert expert["doctor"] == {"score": 100, "errors": 0, "findings": {}}
    chapter3 = (LESSON / "03-demonstrations-by-hand.md").read_text(encoding="utf-8")
    for attempt in teleop["attempts"]:
        verdict = "succeeded" if attempt["kept"] else "discarded"
        assert f"seed {attempt['seed']:>6}  {verdict:<9} {attempt['frames']:>9} frames" in chapter3, attempt
    assert f"Saved 10 episodes ({teleop['frames']:,} frames)" in chapter3
    assert f"Score {teleop['doctor']['score']}/100" in chapter3
    assert teleop["doctor"]["findings"] == {"D4": [0, 2, 4, 8]}
    stages = sorted(a["stage_reached"] for a in teleop["attempts"] if not a["kept"])
    assert stages == [0, 1, 1, 1]  # "three times the jaws reached the cube … once they never got within 3 cm"
    chapter4 = (LESSON / "04-coverage-and-consistency.md").read_text(encoding="utf-8")
    for n, cover in expert["coverage"].items():
        assert f"coverage: {cover['occupied']} of 9 cells" in chapter4, n
    assert f"cover {teleop['coverage']['occupied']} of" in chapter4
    deleted = [a["frames"] for a in teleop["attempts"] if a["kept"]]
    kept_after_filter = sum(deleted) - sum(deleted[i] for i in (0, 2, 4, 8))
    chapter5 = (LESSON / "05-trim-and-filter.md").read_text(encoding="utf-8")
    assert f"Frames: {kept_after_filter}" in chapter5
