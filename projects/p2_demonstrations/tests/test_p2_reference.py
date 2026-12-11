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

import importlib.util
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from benchtop_data import diagnose
from benchtop_data.checks.workspace import start_positions
from benchtop_data.config import DoctorConfig
from benchtop_data.coverage import Sector, grid_coverage
from benchtop_data.dataset import load_dataset
from benchtop_lab.cli import app
from benchtop_lab.data.workspace import recorded_area
from benchtop_lab.teleop.inputs import read_key_script
from benchtop_sim import BenchtopEnv, EnvConfig, PickPlaceTask
from benchtop_sim.teleop.script import pick_place_key_script

if TYPE_CHECKING:
    from types import ModuleType

PROJECT = Path(__file__).resolve().parents[1]
RECORD = PROJECT / "reference" / "runs.json"
LESSON = PROJECT / "lesson"
runner = CliRunner()


def _coverage(root: Path, first: int | None = None) -> dict[str, Any]:
    recorded = recorded_area(root)
    positions = start_positions(load_dataset(root))
    assert recorded is not None
    assert recorded.area is not None
    assert positions is not None
    _, cube = positions.points("cube")
    settings = DoctorConfig().coverage
    grid = grid_coverage(
        cube[:first], recorded.area, rows=settings.rows, cols=settings.cols, margin=settings.margin_m
    )
    return {"counts": grid.counts.tolist(), "occupied": grid.occupied, "cells": grid.cells}


def _area(root: Path) -> dict[str, Any]:
    recorded = recorded_area(root)
    assert recorded is not None
    area = recorded.area
    assert isinstance(area, Sector)
    return {"radius": list(area.radius), "yaw_deg": list(area.yaw_deg)}


def _cube_starts(root: Path) -> list[list[float]]:
    """Where the cube starts in each episode, (x, y) in metres to 0.1 mm: the coverage figure's dots."""
    positions = start_positions(load_dataset(root))
    assert positions is not None
    _, cube = positions.points("cube")
    return [[round(float(x), 4), round(float(y), 4)] for x, y in cube[:, :2]]


def _doctor(root: Path) -> dict[str, Any]:
    report = diagnose(load_dataset(root))
    findings = {f.check_id: list(f.episodes) for f in report.findings if f.severity.value != "info"}
    errors = sum(1 for f in report.findings if f.severity.value == "error")
    return {"score": report.score, "errors": errors, "findings": findings}


def _trim_module() -> ModuleType:
    """The reference solution's `trim.py` (chapter 5), loaded from its file."""
    path = PROJECT / "solution" / "trim.py"
    spec = importlib.util.spec_from_file_location("p2_solution_trim", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    trimmed = tmp_path / "pick_place-teleop-trimmed"
    cuts = _trim_module().trim(teleop, trimmed)
    trimmed_log = json.loads((trimmed / "meta" / "benchtop" / "recording.json").read_text(encoding="utf-8"))
    return {
        "version": 1,
        "description": (
            "P2 lesson reference runs (S45): `benchtop demo pick_place --episodes 100 --cameras none` and "
            "`benchtop teleop pick_place --episodes 10 --cameras none --keys-from` a key script from "
            "pick_place_key_script(env, 10, pause_every=3), then solution/trim.py on it (S46); "
            "re-recorded by tests/test_p2_reference.py."
        ),
        "expert": {
            "episodes": len(expert_log["episodes"]),
            "frames": sum(lengths.elements()),
            "lengths": {str(k): v for k, v in sorted(lengths.items())},
            "doctor": _doctor(expert),
            "coverage": {str(n): _coverage(expert, n) for n in (3, 25, 100)},
            "area": _area(expert),
            "cube_starts": _cube_starts(expert),
        },
        "teleop": {
            "script_steps": len(read_key_script(script)),
            "attempts": attempts,
            "frames": sum(int(ep["frames"]) for ep in log["episodes"]),
            "doctor": _doctor(teleop),
            "coverage": _coverage(teleop),
        },
        "trim": {
            "cuts": cuts,
            "frames": sum(int(ep["frames"]) for ep in trimmed_log["episodes"]),
            "doctor": _doctor(trimmed),
        },
    }


@pytest.mark.slow
def test_the_reference_runs_reproduce_the_record(tmp_path: Path) -> None:
    measured = _record(tmp_path)
    if os.environ.get("BENCHTOP_UPDATE_REFERENCE") == "1":
        RECORD.parent.mkdir(exist_ok=True)
        RECORD.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    assert measured == json.loads(RECORD.read_text(encoding="utf-8"))


def _page(name: str) -> str:
    return (LESSON / name).read_text(encoding="utf-8")


def test_the_lesson_quotes_the_record() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    expert, teleop = record["expert"], record["teleop"]

    chapter1 = _page("01-demonstrations-from-the-expert.md")
    assert f"Saved 100 episodes ({expert['frames']:,} frames)" in chapter1
    quoted = re.search(r"# \{(\d+): (\d+), (\d+): (\d+)\}", chapter1)
    assert quoted is not None
    pairs = dict(zip(quoted.groups()[::2], (int(v) for v in quoted.groups()[1::2]), strict=True))
    assert pairs == expert["lengths"]
    assert expert["doctor"] == {"score": 100, "errors": 0, "findings": {}}

    chapter3 = _page("03-demonstrations-by-hand.md")
    rows = re.findall(r"seed +(\d+) +(succeeded|discarded) +(\d+) frames", chapter3)
    assert [(int(s), v == "succeeded", int(f)) for s, v, f in rows] == [
        (a["seed"], a["kept"], a["frames"]) for a in teleop["attempts"]
    ]
    assert f"({teleop['script_steps']:,} steps)" in chapter3
    assert f"Saved 10 episodes ({teleop['frames']:,} frames)" in chapter3
    assert f"Score {teleop['doctor']['score']}/100" in chapter3
    kept = [a for a in teleop["attempts"] if a["kept"]]
    idle = teleop["doctor"]["findings"]["D4"]
    assert teleop["doctor"]["findings"] == {"D4": idle}
    assert f"Episodes {', '.join(map(str, idle))}" in chapter3
    paused = [kept[i]["seed"] for i in idle]
    assert f"seeds {', '.join(map(str, paused[:-1]))} and {paused[-1]}" in chapter3
    lengths = [a["frames"] for a in kept]
    assert f"from {min(lengths)} to {max(lengths)} frames" in chapter3
    failed = [a["stage_reached"] for a in teleop["attempts"] if not a["kept"]]
    # "three times the jaws reached the cube without getting hold of it, once they never got within 3 cm"
    assert sorted(failed) == [0, 1, 1, 1]
    assert (len(failed), len(teleop["attempts"])) == (4, 14)
    assert "Four of fourteen attempts failed" in chapter3

    chapter4 = _page("04-coverage-and-consistency.md")
    quoted_cover = [int(n) for n in re.findall(r"coverage: (\d+) of 9 cells", chapter4)]
    assert quoted_cover == [expert["coverage"][n]["occupied"] for n in ("3", "25", "100")]
    assert f"cover {teleop['coverage']['occupied']} of" in chapter4

    chapter5 = _page("05-trim-and-filter.md")
    kept_after_filter = sum(lengths) - sum(lengths[i] for i in idle)
    assert f"Frames: {kept_after_filter}" in chapter5
    assert f"{len(kept) - len(idle)} episodes · {kept_after_filter:,} frames" in chapter5


def test_chapter_5_quotes_the_trim_run() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    kept = [a for a in record["teleop"]["attempts"] if a["kept"]]
    lengths = [a["frames"] for a in kept]
    idle = record["teleop"]["doctor"]["findings"]["D4"]
    kept_after_filter = sum(lengths) - sum(lengths[i] for i in idle)
    chapter5 = _page("05-trim-and-filter.md")
    trim = record["trim"]
    cut = [(k, n) for k, n in enumerate(trim["cuts"]) if n]
    assert [k for k, _ in cut] == idle
    shown = ", ".join(f"{k} ({n})" for k, n in cut)
    assert f"Trimmed {len(cut)} of {len(kept)} episodes, {sum(trim['cuts'])} frames in all" in chapter5
    assert f"Episodes trimmed (frames cut): {shown}" in chapter5
    assert f"{len(kept)} episodes · {trim['frames']:,} frames" in chapter5
    assert trim["frames"] == sum(lengths) - sum(trim["cuts"])
    assert trim["doctor"] == {"score": 100, "errors": 0, "findings": {}}
    assert f"Score {trim['doctor']['score']}/100: 0 errors, 0 warnings" in chapter5
    assert len({n for _, n in cut}) == 1  # every pause was the same length
    assert f"{cut[0][1]} frames from each paused episode" in chapter5
    keep = round(_trim_module().KEEP_SECONDS * 30)
    words = {4: "four"}
    assert (
        f"The {words[len(idle)]} paused episodes start with about {(cut[0][1] + keep) / 30:.1f}&nbsp;s"
        in chapter5
    )
    assert f"Each pause was {cut[0][1] + keep} still frames; the script\n  keeps the first {keep}" in chapter5
    removed = sum(lengths) - kept_after_filter
    share = f"{100 * sum(trim['cuts']) / sum(lengths):.1f}&nbsp;% of {sum(lengths):,}"
    assert f"Trimming removed {sum(trim['cuts'])} frames, {share}; filtering removed {removed:,}" in chapter5
