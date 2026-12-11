# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P5 end to end: the notebook's dry run trains both policies, and its bundle is graded as a hand-in.

The P5 notebook runs top to bottom in its CPU dry run (`BENCHTOP_DRY_RUN=1`: one 64-pixel demonstration, two
training steps per policy, one graded episode), with the opt-in exam step, exactly as Kaggle would run it at
full size. Its `checkpoints.zip` is unzipped into a fresh project folder holding the rubric and the solution's
reflections, and `benchtop grade .` grades both policies with chapter 6's command (one episode per policy, so
the run is practice and never official). The rubric is the project's with one change, the dry run's 64-pixel
cameras, as the notebook's own dry-run rubrics are. The two-step policies cannot succeed, so the success and
route bars are measured and not met; every other criterion of the rubric (the comparison artifact and both
reflections) must be met. No trained P5 pair has been graded for the reference yet (ADR-051).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Final

import pytest

from benchtop_lab.notebooks import DRY_RUN, RECIPES

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]
REPO: Final = PROJECT.parents[1]
RECIPE: Final = "p5_diffusion"


def _dry_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    env = {"BENCHTOP_DRY_RUN": "1", "BENCHTOP_MEASURE": "1", "BENCHTOP_NOTEBOOK_ROOT": str(run)}
    done = subprocess.run(  # the documented command: uv run python tools/notebooks.py run p5_diffusion
        [sys.executable, str(REPO / "tools" / "notebooks.py"), "run", RECIPE],
        cwd=tmp_path,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=2400,
        check=False,
    )
    assert done.returncode == 0, (done.stdout[-3000:], done.stderr[-3000:])
    assert "[notebook] every cell ran" in done.stderr
    record = json.loads((run / "notebook-run.json").read_text(encoding="utf-8"))
    assert (record["recipe"], record["dry_run"], record["precision"]) == (RECIPE, True, "no")
    steps = [step["name"] for step in record["steps"]]
    assert steps == ["record", "strip", "train", "grade", "exam", "train-act"]  # ACT last (ADR-060)
    assert "lerobot-train --policy.type=act" in record["commands"]["train-act"]
    assert "--output_dir=" + str(run / "train-act") in record["commands"]["train-act"]
    assert record["grade"]["suites"]["nominal"]["episodes"] == 1
    exam = record["exam"]  # one episode per suite of the measurement rubric: practice, so never evidence
    assert exam["official"] is False
    assert exam["exam_salt"] == RECIPES[RECIPE].project
    assert [criterion["level"] for criterion in exam["grade"]["criteria"]] == ["pass", "merit", "merit"]
    return run


def test_the_notebooks_bundle_is_a_hand_in_that_benchtop_grade_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # the dry run must not need the network:
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))  # nor torchvision's cached ImageNet weights
    run = _dry_run(tmp_path)

    with zipfile.ZipFile(run / "checkpoints.zip") as bundle:
        names = bundle.namelist()
        assert {name.split("/")[0] for name in names} == {"diffusion", "act"}
        assert {"diffusion/config.json", "act/config.json"} <= set(names)
        assert {"diffusion/model.safetensors", "act/model.safetensors"} <= set(names)
        hand_in = tmp_path / PROJECT.name
        hand_in.mkdir()
        # The project's rubric at the dry run's 64-pixel cameras, as the notebook's own dry-run rubrics are
        # (the grader refuses a checkpoint whose cameras differ from the rubric's; ARCHITECTURE §8).
        rubric = (PROJECT / "rubric.yaml").read_text(encoding="utf-8")
        assert DRY_RUN.image_size is not None
        height, width = DRY_RUN.image_size
        size = f"[{height}, {width}]"
        assert rubric.count("\nimage_size: [128, 128]\n") == 1
        line = "\nimage_size: [128, 128]\n"
        dry = rubric.replace(line, f"\nimage_size: {size}\n")
        (hand_in / "rubric.yaml").write_text(dry, encoding="utf-8")
        shutil.copy(PROJECT / "solution" / "reflections.md", hand_in / "reflections.md")
        bundle.extractall(hand_in / "outputs")  # chapter 5: unzip checkpoints.zip -d .../outputs/

    out = tmp_path / "grade"
    command = [
        sys.executable, "-m", "benchtop_lab", "grade", ".",
        "--policy", "diffusion=outputs/diffusion", "--policy", "act=outputs/act",
        "--device", "cpu", "--episodes", "1", "--no-videos", "--out", str(out),
    ]  # fmt: skip
    done = subprocess.run(command, cwd=hand_in, capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, (done.stdout[-3000:], done.stderr[-3000:])
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["official"] is False
    assert {policy["id"] for policy in results["policies"]} == {"diffusion", "act"}
    criteria = {
        (
            c["level"],
            c["criterion"].get("reflection") or c["criterion"].get("artifact") or c["criterion"]["metric"],
        ): c["met"]
        for c in results["grade"]["criteria"]
    }
    assert criteria[("merit", "predictions")] is True
    assert criteria[("distinction", "averaging_comparison")] is True
    assert criteria[("distinction", "collisions")] is True
    assert criteria[("pass", "success_lb95")] is False  # two training steps, one episode
    assert (out / "report.html").is_file()
