# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P4 end to end: the notebook's dry run trains both policies, and its bundle is graded as a hand-in.

The P4 notebook runs top to bottom in its CPU dry run (`BENCHTOP_DRY_RUN=1`: one 64-pixel demonstration, two
training steps per policy, one graded episode), training `act_vision` and then the ablation `act_front_only`
on the training set without the wrist camera, exactly as Kaggle would run it at full size. Its
`checkpoints.zip` is unzipped into a fresh project folder holding the rubric and the solution's reflections,
and `benchtop grade .` grades both policies with chapter 6's command (one episode per suite and policy, so the
run is practice and never official). The rubric is the project's with one change, the dry run's 64-pixel
cameras, as the notebook's own dry-run rubrics are. Two-step policies cannot succeed, so the success bars are
measured and not met; every other criterion (the verified wrist ablation and both reflections) must be met.
No trained P4 pair has been graded for the reference yet (ADR-051, ADR-066).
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

from benchtop_lab.notebooks import DRY_RUN

pytestmark = pytest.mark.slow

PROJECT: Final = Path(__file__).resolve().parents[1]
REPO: Final = PROJECT.parents[1]
RECIPE: Final = "p4_act_vision"


def _dry_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    env = {"BENCHTOP_DRY_RUN": "1", "BENCHTOP_NOTEBOOK_ROOT": str(run)}
    done = subprocess.run(  # the documented command: uv run python tools/notebooks.py run p4_act_vision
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
    assert steps == ["record", "strip", "train", "grade", "strip-act_front_only", "train-act_front_only"]
    strip = record["commands"]["strip-act_front_only"]
    assert "--operation.type=remove_feature" in strip  # the record keeps the shell-quoted command
    assert "observation.images.wrist" in strip
    assert "observation.environment_state" not in strip  # from the pose-free training set
    train = record["commands"]["train-act_front_only"]
    assert "--dataset.root=" + str(run / "data" / "act_front_only") in train
    assert "--job_name=p4_act_front_only" in train
    assert record["grade"]["suites"]["nominal"]["episodes"] == 1
    assert record["exam"] is None
    return run


def test_the_notebooks_bundle_is_a_hand_in_that_benchtop_grade_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # the dry run must not need the network:
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))  # nor torchvision's cached ImageNet weights
    run = _dry_run(tmp_path)

    hand_in = tmp_path / PROJECT.name
    hand_in.mkdir()
    with zipfile.ZipFile(run / "checkpoints.zip") as bundle:
        names = bundle.namelist()
        assert {name.split("/")[0] for name in names} == {"act_vision", "act_front_only"}
        assert {"act_vision/config.json", "act_front_only/config.json"} <= set(names)
        bundle.extractall(hand_in / "outputs")  # chapter 4: unzip checkpoints.zip -d .../outputs/
    front_only = json.loads((hand_in / "outputs" / "act_front_only" / "config.json").read_text("utf-8"))
    assert "observation.images.wrist" not in front_only["input_features"]
    assert "observation.images.front" in front_only["input_features"]

    rubric = (PROJECT / "rubric.yaml").read_text(encoding="utf-8")
    assert DRY_RUN.image_size is not None
    height, width = DRY_RUN.image_size
    line = "\nimage_size: [128, 128]\n"
    assert rubric.count(line) == 1
    dry = rubric.replace(line, f"\nimage_size: [{height}, {width}]\n")
    (hand_in / "rubric.yaml").write_text(dry, encoding="utf-8")
    shutil.copy(PROJECT / "solution" / "reflections.md", hand_in / "reflections.md")

    out = tmp_path / "grade"
    command = [
        sys.executable, "-m", "benchtop_lab", "grade", ".",
        "--policy", "act_vision=outputs/act_vision", "--policy", "act_front_only=outputs/act_front_only",
        "--device", "cpu", "--episodes", "1", "--no-videos", "--out", str(out),
    ]  # fmt: skip
    done = subprocess.run(command, cwd=hand_in, capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, (done.stdout[-3000:], done.stderr[-3000:])
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["official"] is False
    policies = {policy["id"]: policy for policy in results["policies"]}
    assert set(policies) == {"act_vision", "act_front_only"}
    assert policies["act_vision"]["checkpoint_sha256"] != policies["act_front_only"]["checkpoint_sha256"]
    criteria = {
        (
            c["level"],
            c["criterion"].get("reflection") or c["criterion"].get("artifact") or c["criterion"]["metric"],
        ): c
        for c in results["grade"]["criteria"]
    }
    assert criteria[("merit", "predictions")]["met"] is True
    assert criteria[("distinction", "ablation")]["met"] is True
    ablation = criteria[("distinction", "wrist_ablation")]
    assert ablation["met"] is True, ablation["detail"]
    assert ablation["detail"].endswith("`act_front_only` reads no `wrist` camera")
    assert criteria[("pass", "success_lb95")]["met"] is False  # two training steps, one episode
    assert criteria[("merit", "success_lb95")]["met"] is False  # the robustness bar, honestly not met either
    assert results["grade"]["achieved"] == "fail"  # Pass needs the success bar: no level is claimed (ADR-066)
    assert (out / "report.html").is_file()
