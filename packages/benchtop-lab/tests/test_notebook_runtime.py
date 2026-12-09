# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a GPU notebook runs around its commands: platform, steps, GPU sampling, the run's record (S39)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchtop_core.compat import AcceleratorInfo
from benchtop_core.errors import BenchtopError
from benchtop_lab.notebooks import (
    RECORD_VERSION,
    StepResult,
    bundle_checkpoints,
    default_root,
    detect_platform,
    dry_run_requested,
    get_recipe,
    gpu_memory_used_mib,
    grade_summary,
    plan_run,
    run_step,
    spec_rows,
    write_record,
)
from benchtop_lab.notebooks import runtime as runtime_module


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, "kaggle"),
        ({"COLAB_RELEASE_TAG": "release-colab_20261201"}, "colab"),
        ({"COLAB_GPU": "1"}, "colab"),
        ({"KAGGLE_KERNEL_RUN_TYPE": ""}, "local"),
        ({}, "local"),
    ],
)
def test_detect_platform(environ: dict[str, str], expected: str) -> None:
    assert detect_platform(environ) == expected


@pytest.mark.parametrize(("value", "expected"), [("1", True), (" TRUE ", True), ("0", False), ("", False)])
def test_dry_run_requested(value: str, expected: bool) -> None:
    assert dry_run_requested({"BENCHTOP_DRY_RUN": value}) is expected


def test_default_roots() -> None:
    assert default_root("kaggle", "p4_act_vision") == Path("/kaggle/working/p4_act_vision")
    assert default_root("colab", "p5_diffusion") == Path("/content/p5_diffusion")
    assert default_root("local", "p6_smolvla") == Path("outputs/benchtop/notebooks/p6_smolvla")


def test_gpu_memory_reads_the_busiest_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/nvidia-smi")
    calls: list[list[str]] = []

    def fake(argv: list[str], **_: Any) -> Any:
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="5120\n812\n")

    assert gpu_memory_used_mib(fake) == 5120
    assert calls[0][1] == "--query-gpu=memory.used"
    assert gpu_memory_used_mib(lambda *_a, **_k: SimpleNamespace(returncode=9, stdout="")) is None
    assert gpu_memory_used_mib(lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="[N/A]")) is None

    def broken(*_: Any, **__: Any) -> Any:
        raise subprocess.TimeoutExpired("nvidia-smi", 10)

    assert gpu_memory_used_mib(broken) is None


def test_gpu_memory_without_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert gpu_memory_used_mib(lambda *_a, **_k: pytest.fail("must not run")) is None


def test_run_step_streams_logs_and_keeps_the_gpu_peak(tmp_path: Path) -> None:
    samples = iter([100, None, 900, 400])
    lines: list[str] = []
    result = run_step(
        "train",
        ("-c", "import time; print('step 1'); time.sleep(0.3); print('step 2')"),
        log_dir=tmp_path / "logs",
        display="lerobot-train --steps=2",
        echo=lines.append,
        probe=lambda: next(samples, 400),
        sample_every=0.05,
    )
    assert lines == ["$ lerobot-train --steps=2", "step 1", "step 2"]
    assert result.name == "train"
    assert result.command == "lerobot-train --steps=2"
    assert result.peak_gpu_mib == 900
    assert result.seconds >= 0.3
    assert Path(result.log).read_text(encoding="utf-8") == "step 1\nstep 2\n"


def test_run_step_passes_extra_environment(tmp_path: Path) -> None:
    lines: list[str] = []
    run_step(
        "record",
        ("-c", "import os; print(os.environ['BENCHTOP_TEST_VALUE'])"),
        log_dir=tmp_path,
        display="x",
        echo=lines.append,
        env={"BENCHTOP_TEST_VALUE": "42"},
        probe=lambda: None,
    )
    assert lines[-1] == "42"


def test_interrupting_a_step_stops_its_command(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    script = (
        f"import os, time, pathlib; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "print('started', flush=True); time.sleep(60)"
    )

    def interrupt(line: str) -> None:
        if line == "started":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_step("train", ("-c", script), log_dir=tmp_path, display="x", echo=interrupt, probe=lambda: None)
    pid = int(pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # reaped: no process with that id is left


def test_stop_kills_a_command_that_ignores_terminate(tmp_path: Path) -> None:
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); "
        "time.sleep(60)"
    )
    with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True) as child:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        runtime_module._stop(child, grace=0.2)
        assert child.returncode == -signal.SIGKILL


def test_run_step_failure_names_the_step_its_last_lines_and_the_log(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError) as raised:
        run_step(
            "grade",
            ("-c", "import sys; print('working'); print('boom', file=sys.stderr); sys.exit(3)"),
            log_dir=tmp_path,
            display="benchtop grade",
            echo=lambda _line: None,
            probe=lambda: None,
        )
    error = raised.value
    assert "The grade step failed (exit status 3)" in error.what
    assert "boom" in error.cause
    assert str(tmp_path / "grade.log") in error.fix


def _results(path: Path) -> None:
    path.mkdir(parents=True)
    suite = {"suite_id": "nominal", "n": 30, "successes": 21, "rate": 0.7, "lb95": 0.52123,
             "taxonomy_counts": {"timeout": 5, "dropped_object": 4}}  # fmt: skip
    results = {
        "grade": "pass",
        "policies": [{"suites": [suite]}],
        "official": True,
        "rubric_sha256": "a" * 64,
        "seed_list_sha256": "b" * 64,
        "exam_salt": "p4_seeing_is_believing",
    }
    (path / "results.json").write_text(json.dumps(results), encoding="utf-8")


def test_grade_summary(tmp_path: Path) -> None:
    _results(tmp_path / "grade")
    summary = grade_summary(tmp_path / "grade")
    assert summary == {
        "grade": "pass",
        "suites": {
            "nominal": {
                "episodes": 30,
                "successes": 21,
                "rate": 0.7,
                "lb95": 0.5212,
                "failure_categories": {"dropped_object": 4, "timeout": 5},
            }
        },
        "official": True,
        "rubric_sha256": "a" * 64,
        "seed_list_sha256": "b" * 64,
        "exam_salt": "p4_seeing_is_believing",
    }


def test_grade_summary_without_results(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="No grading results"):
        grade_summary(tmp_path)


def test_write_record(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p4_act_vision"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    t4 = AcceleratorInfo("cuda", "Tesla T4", 2, 14.74, (7, 5), "2.15.0", "12.8")
    steps = [
        StepResult("record", "benchtop demo pick_place", 600.0, None, "logs/record.log"),
        StepResult("train", "lerobot-train", 7200.0, 9300, "logs/train.log"),
        StepResult("grade", "benchtop grade", 300.0, 2100, "logs/grade.log"),
    ]
    when = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
    record = write_record(
        tmp_path / "notebook-run.json",
        plan,
        platform="kaggle",
        accelerator=t4,
        precision="fp16",
        steps=steps,
        grade={"grade": "pass"},
        versions={"benchtop": "0.1.0", "lerobot": "0.7.0"},
        now=when,
    )
    assert json.loads((tmp_path / "notebook-run.json").read_text(encoding="utf-8")) == record
    assert record["schema_version"] == RECORD_VERSION
    assert record["recipe"] == "p4_act_vision"
    assert record["dry_run"] is False
    assert record["created"] == "2026-12-04T12:00:00+00:00"
    assert record["accelerator"]["bf16_native"] is False
    assert record["accelerator"]["capability"] == [7, 5]
    assert record["precision"] == "fp16"
    assert record["peak_gpu_mib"] == 9300
    assert record["commands"]["train"] == "lerobot-train"
    assert [s["name"] for s in record["steps"]] == ["record", "train", "grade"]
    assert record["exam"] is None


def test_write_record_keeps_the_exam_measurement(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p6_smolvla"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    t4 = AcceleratorInfo("cuda", "Tesla T4", 1, 14.74, (7, 5), "2.15.0", "12.8")
    _results(tmp_path / "exam")
    exam = grade_summary(tmp_path / "exam")
    record = write_record(
        tmp_path / "notebook-run.json", plan, platform="colab", accelerator=t4, precision="fp16",
        steps=[StepResult("exam", "benchtop grade", 3600.0, 2000, "logs/exam.log")], grade=None,
        versions={}, exam=exam,
    )  # fmt: skip
    assert record["exam"] == exam
    assert record["exam"]["rubric_sha256"] == "a" * 64


def test_write_record_without_a_gpu(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cpu", precision="no", dry_run=True)
    cpu = AcceleratorInfo("cpu", "CPU", 0, None, None, "2.15.0", None)
    record = write_record(
        tmp_path / "r.json", plan, platform="local", accelerator=cpu, precision="no",
        steps=[StepResult("record", "x", 1.0, None, "l")], grade=None, versions={},
    )  # fmt: skip
    assert record["peak_gpu_mib"] is None
    assert record["dry_run"] is True


def test_spec_rows() -> None:
    rows = [("Device", "Tesla T4"), ("Precision", "fp16")]
    assert spec_rows(rows) == "Device     Tesla T4\nPrecision  fp16"
    assert spec_rows([]) == ""


def _checkpoint(folder: Path, weights: bytes) -> None:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"type": "x"}', encoding="utf-8")
    (folder / "model.safetensors").write_bytes(weights)
    (folder / "policy_preprocessor.json").write_text("{}", encoding="utf-8")


def test_bundle_checkpoints_lays_out_the_projects_outputs_folder(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    assert plan.compare_checkpoint is not None
    _checkpoint(plan.checkpoint, b"diffusion weights")
    _checkpoint(plan.compare_checkpoint, b"act weights")
    path = bundle_checkpoints(plan)
    assert path == tmp_path / "checkpoints.zip"
    assert not list(tmp_path.glob("*.partial")), "the half-written zip is renamed, not left behind"
    with zipfile.ZipFile(path) as bundle:
        names = sorted(bundle.namelist())
        assert names == [
            f"{policy}/{file}"
            for policy in ("act", "diffusion")
            for file in ("config.json", "model.safetensors", "policy_preprocessor.json")
        ]
        assert bundle.read("act/model.safetensors") == b"act weights"
        assert bundle.read("diffusion/model.safetensors") == b"diffusion weights"
        assert bundle.getinfo("act/model.safetensors").compress_type == zipfile.ZIP_STORED
        assert bundle.getinfo("act/config.json").compress_type == zipfile.ZIP_DEFLATED


def test_bundle_without_the_comparison_holds_diffusion_only(tmp_path: Path) -> None:
    recipe = get_recipe("p5_diffusion")
    plan = plan_run(recipe, tmp_path, device="cuda", precision="fp16", dry_run=False, compare=False)
    _checkpoint(plan.checkpoint, b"w")
    with zipfile.ZipFile(bundle_checkpoints(plan)) as bundle:
        assert {name.split("/")[0] for name in bundle.namelist()} == {"diffusion"}


def test_bundle_refuses_a_missing_checkpoint_and_leaves_no_zip(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    _checkpoint(plan.checkpoint, b"w")  # ACT's training did not finish
    with pytest.raises(BenchtopError, match="act checkpoint is missing") as caught:
        bundle_checkpoints(plan)
    assert "Set ROOT to a new folder" in caught.value.fix
    assert not (tmp_path / "checkpoints.zip").exists()


def test_bundle_refuses_a_recipe_without_a_hand_in(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p4_act_vision"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    with pytest.raises(BenchtopError, match="no hand-in bundle"):
        bundle_checkpoints(plan)


def test_bundle_of_the_primary_alone_before_the_comparison_has_trained(tmp_path: Path) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    _checkpoint(plan.checkpoint, b"w")  # notebook section 9: ACT trains later, in section 10
    with zipfile.ZipFile(bundle_checkpoints(plan, comparison=False)) as bundle:
        assert {name.split("/")[0] for name in bundle.namelist()} == {"diffusion"}


def test_a_failed_bundle_write_leaves_no_partial_file_and_keeps_the_old_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = plan_run(get_recipe("p5_diffusion"), tmp_path, device="cuda", precision="fp16", dry_run=False)
    assert plan.compare_checkpoint is not None
    _checkpoint(plan.checkpoint, b"d")
    _checkpoint(plan.compare_checkpoint, b"a")
    first = bundle_checkpoints(plan, comparison=False).read_bytes()

    def disk_full(*_: object, **__: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(zipfile.ZipFile, "write", disk_full)
    with pytest.raises(OSError, match="No space left"):
        bundle_checkpoints(plan)
    assert not (tmp_path / "checkpoints.zip.partial").exists()
    assert (tmp_path / "checkpoints.zip").read_bytes() == first, "the diffusion-only bundle survives"
