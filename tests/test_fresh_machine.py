# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The fresh-machine run (S63, ADR-069): its plan matches the docs, its verdicts and its record are honest."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

import fresh_machine as fm
from benchtop_lab.doctor.checks import GL_PACKAGES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
INSTALL_MD = (ROOT / "docs" / "start" / "install.md").read_text(encoding="utf-8")
DOCKERFILE = (ROOT / "docker" / "fresh-machine" / "Dockerfile").read_text(encoding="utf-8")
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "fresh-machine.yml"
SETUP_ACTION = ROOT / ".github" / "actions" / "setup" / "action.yml"

DOCTOR_OK: dict[str, Any] = {
    "results": [
        {"id": "python", "status": "pass", "required": True},
        {"id": "ffmpeg", "status": "warn", "required": False},
        {"id": "mujoco-render", "status": "pass", "required": True},
    ]
}


def doctor_with(**statuses: str) -> dict[str, Any]:
    results = [dict(r) for r in DOCTOR_OK["results"]]
    for r in results:
        r["status"] = statuses.get(str(r["id"]).replace("-", "_"), r["status"])
    return {"results": results}


# --- The plan is what the docs tell a learner ---


def test_the_install_and_quickstart_commands_are_install_mds_word_for_word() -> None:
    assert " ".join(fm.INSTALL) in INSTALL_MD
    assert " ".join(fm.QUICKSTART) in INSTALL_MD
    assert "export UV_NO_SYNC=1" in INSTALL_MD
    assert "uv run benchtop doctor" in INSTALL_MD


def test_install_md_names_the_packages_the_doctor_and_the_image_install() -> None:
    assert GL_PACKAGES in INSTALL_MD
    assert "export MUJOCO_GL=egl" in INSTALL_MD
    apt = re.search(r"apt-get install[^\n]*\\\n\s+([^\n]+)", DOCKERFILE)
    assert apt is not None
    image = set(apt.group(1).split()) - {"\\"}
    assert set(GL_PACKAGES.split()[4:]) <= image  # after `sudo apt-get install -y`
    assert image - set(GL_PACKAGES.split()) == {"ca-certificates", "git"}, "install only what the docs ask"


def test_the_image_is_stock_ubuntu_with_no_python_and_the_pinned_uv() -> None:
    assert re.search(r"^FROM ubuntu:\d+\.\d+$", DOCKERFILE, re.MULTILINE)
    setup = yaml.safe_load(SETUP_ACTION.read_text(encoding="utf-8"))
    version = next(s for s in setup["runs"]["steps"] if "setup-uv" in str(s.get("uses")))["with"]["version"]
    assert re.search(rf"ghcr\.io/astral-sh/uv:{re.escape(version)}@sha256:[0-9a-f]{{64}} ", DOCKERFILE)
    assert "USER learner" in DOCKERFILE
    assert "ENV MUJOCO_GL=egl" in DOCKERFILE


def test_the_plan_runs_setup_then_the_quickstart_then_p0_to_p3() -> None:
    assert [s.id for s in fm.plan(clone=False)] == [
        "install",
        "version",
        "doctor",
        "first-grade",
        "p0",
        "p1",
        "p2",
        "p3",
    ]
    assert [s.id for s in fm.plan(clone=True)][:2] == ["clone", "install"]
    synced = {s.id: s.synced for s in fm.plan(clone=True)}
    assert not synced["clone"]
    assert not synced["install"]
    assert all(synced[i] for i in ("version", "doctor", "first-grade", "p0", "p1", "p2", "p3"))


@pytest.mark.parametrize("run", fm.PROJECTS, ids=[p.project for p in fm.PROJECTS])
def test_every_project_test_exists_and_is_marked_slow(run: fm.ProjectRun) -> None:
    for node in run.tests:
        path, _, name = node.partition("::")
        source = (ROOT / path).read_text(encoding="utf-8")
        assert "pytest.mark.slow" in source, f"{path}: `-m slow` would deselect it"
        if name:
            assert re.search(rf"^def {name}\(", source, re.MULTILINE), f"{node} does not exist"


def test_only_p0_needs_rendering() -> None:
    assert [p.project for p in fm.PROJECTS if p.needs_render] == ["p0"]
    assert "--no-videos" in fm.QUICKSTART


# --- Verdicts ---


@pytest.mark.parametrize(
    ("report", "allow", "expected"),
    [
        (DOCTOR_OK, False, (True, True)),
        (doctor_with(ffmpeg="fail"), False, (True, True)),  # optional checks never decide
        (doctor_with(mujoco_render="fail"), False, (False, False)),
        (doctor_with(mujoco_render="fail"), True, (True, False)),
        (doctor_with(mujoco_render="fail", python="fail"), True, (False, False)),
        (doctor_with(python="fail"), True, (False, True)),
        ({"results": "nope"}, True, (False, False)),
        ({}, False, (False, False)),
    ],
)
def test_doctor_verdict(report: dict[str, Any], allow: bool, expected: tuple[bool, bool]) -> None:
    passed, renders, note = fm.doctor_verdict(report, allow_no_render=allow)
    assert (passed, renders) == expected
    assert bool(note) != (passed and renders)


def test_grade_level_reads_the_results_and_tolerates_anything_else(tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    assert fm.grade_level(results) is None
    results.write_text("{not json", encoding="utf-8")
    assert fm.grade_level(results) is None
    results.write_text(json.dumps({"grade": {"level": 3}}), encoding="utf-8")
    assert fm.grade_level(results) is None
    results.write_text(json.dumps(["grade"]), encoding="utf-8")
    assert fm.grade_level(results) is None
    results.write_text(json.dumps({"grade": {"level": "pass"}}), encoding="utf-8")
    assert fm.grade_level(results) == "pass"


# --- The run, with a stand-in for every command ---


class FakeMachine:
    """Plays every command: records what ran, writes what the real programs would write."""

    def __init__(
        self,
        workdir: Path,
        *,
        doctor: dict[str, Any] | None = None,
        level: str = "pass",
        codes: Mapping[str, int | None] | None = None,
        seconds: float = 2.0,
    ) -> None:
        self.workdir = workdir
        self.doctor = DOCTOR_OK if doctor is None else doctor
        self.level = level
        self.codes = codes or {}
        self.seconds = seconds
        self.ran: list[tuple[str, tuple[str, ...], dict[str, str]]] = []

    def __call__(
        self, argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float, log: Path
    ) -> tuple[int | None, float]:
        step = log.stem
        self.ran.append((step, tuple(argv), dict(env)))
        if step == "doctor":
            log.write_text("warning: something uv said\n" + json.dumps(self.doctor), encoding="utf-8")
        elif step == "first-grade":
            out = self.workdir / fm.QUICKSTART_OUT
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps({"grade": {"level": self.level}}), encoding="utf-8")
        default = 0 if step != "doctor" or self.doctor is DOCTOR_OK else 1
        return self.codes.get(step, default), self.seconds


def run(tmp_path: Path, fake: FakeMachine, **kwargs: Any) -> fm.Record:
    said: list[str] = []
    record = fm.execute(
        workdir=fake.workdir, record_dir=tmp_path / "record", runner=fake, say=said.append, **kwargs
    )
    assert len(said) == len(record.steps)
    return record


def statuses(record: fm.Record) -> dict[str, str]:
    return {s.id: s.status for s in record.steps}


def test_a_clean_run_passes_and_writes_its_record(tmp_path: Path) -> None:
    fake = FakeMachine(tmp_path / "clone")
    record = run(tmp_path, fake, source="file:///src")
    assert set(statuses(record).values()) == {"passed"}
    assert record.ok
    assert record.within_budget
    assert record.render
    assert record.quickstart_seconds == 6.0  # version, doctor, first grade
    assert fake.ran[0][1] == ("git", "clone", "--depth", "1", "file:///src", str(tmp_path / "clone"))
    assert fake.ran[1][1] == fm.INSTALL
    env = {step: e for step, _, e in fake.ran}
    assert "UV_NO_SYNC" not in env["clone"]
    assert "UV_NO_SYNC" not in env["install"]
    assert all(env[s]["UV_NO_SYNC"] == "1" for s in ("version", "doctor", "first-grade", "p0", "p3"))
    assert all("VIRTUAL_ENV" not in e for e in env.values())
    data = json.loads((tmp_path / "record" / "fresh-machine.json").read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["within_budget"] is True
    assert data["quickstart_seconds"] == 6.0
    assert [s["id"] for s in data["steps"]][-4:] == ["p0", "p1", "p2", "p3"]
    assert set(data["machine"]) == {"system", "release", "machine", "cpus", "driver_python", "mujoco_gl"}
    summary = (tmp_path / "record" / "fresh-machine.md").read_text(encoding="utf-8")
    assert "## Fresh-machine run: passed" in summary
    assert (
        "**Quickstart to first graded result: 6 s** (budget 600 s, downloads excluded): within budget"
        in summary
    )


def test_without_a_source_the_run_uses_the_clone_it_is_in(tmp_path: Path) -> None:
    fake = FakeMachine(tmp_path)
    record = run(tmp_path, fake)
    assert record.ok
    assert next(s for s, _, _ in fake.ran) == "install"


def test_a_failed_quickstart_step_stops_the_run(tmp_path: Path) -> None:
    fake = FakeMachine(tmp_path, codes={"version": 2})
    record = run(tmp_path, fake)
    assert statuses(record) == {
        "install": "passed",
        "version": "failed",
        **dict.fromkeys(("doctor", "first-grade", "p0", "p1", "p2", "p3"), "skipped"),
    }
    assert not record.ok
    assert not record.within_budget
    assert record.steps[-1].note == "not run: step version failed"
    assert "not reached (a step before it did not pass)" in fm.summary(record)
    assert "FAILED" in fm.summary(record)


def test_a_failed_install_stops_everything_after_it(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, codes={"install": None}))
    assert statuses(record)["install"] == "timed out"
    assert {s.status for s in record.steps[1:]} == {"skipped"}
    assert not record.ok


def test_a_failed_project_does_not_stop_the_other_projects(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, codes={"p1": 1}))
    assert statuses(record) | {"p1": "passed"} == dict.fromkeys(statuses(record), "passed")
    assert statuses(record)["p1"] == "failed"
    assert record.within_budget
    assert not record.ok


def test_the_first_grade_must_be_a_pass(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, level="fail"))
    first = next(s for s in record.steps if s.id == "first-grade")
    assert (first.status, first.note) == ("failed", "expected grade pass, got fail")
    assert not record.ok


def test_a_doctor_failure_fails_the_run_even_if_rendering_may_be_missing(tmp_path: Path) -> None:
    fake = FakeMachine(tmp_path, doctor=doctor_with(python="fail"))
    record = run(tmp_path, fake, allow_no_render=True)
    doctor = next(s for s in record.steps if s.id == "doctor")
    assert (doctor.status, doctor.note) == ("failed", "required checks failed: python")
    assert not record.ok


def test_a_doctor_with_no_json_fails(tmp_path: Path) -> None:
    class Silent(FakeMachine):
        def __call__(
            self, argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float, log: Path
        ) -> tuple[int | None, float]:
            code, seconds = super().__call__(argv, cwd, env, timeout_s, log)
            if log.stem == "doctor":
                log.write_text("Traceback: boom\n", encoding="utf-8")
            return code, seconds

    record = run(tmp_path, Silent(tmp_path))
    assert (
        next(s for s in record.steps if s.id == "doctor").note == "no JSON report from benchtop doctor --json"
    )
    assert not record.ok


def test_no_rendering_without_permission_fails(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, doctor=doctor_with(mujoco_render="fail")))
    assert statuses(record)["doctor"] == "failed"
    assert not record.ok


def test_no_rendering_with_permission_runs_state_only_and_skips_p0(tmp_path: Path) -> None:
    fake = FakeMachine(tmp_path, doctor=doctor_with(mujoco_render="fail"))
    record = run(tmp_path, fake, allow_no_render=True)
    assert statuses(record) == {**dict.fromkeys(statuses(record), "passed"), "p0": "skipped"}
    assert "p0" not in [s for s, _, _ in fake.ran]
    assert record.ok
    assert not record.render
    assert "rendering unavailable (state-only run)" in fm.summary(record)
    assert "needs offscreen rendering, which this machine lacks" in fm.summary(record)


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(DOCTOR_OK),
        "warning: {weird} braces\n" + json.dumps(DOCTOR_OK),
        json.dumps(DOCTOR_OK) + "\nresource_tracker: leaked {1} semaphore\n",
        "uv: note\n" + json.dumps(DOCTOR_OK, indent=2) + "\n{trailing}",
    ],
)
def test_the_doctor_report_is_found_among_other_output(text: str) -> None:
    assert fm.doctor_report(text) == DOCTOR_OK


@pytest.mark.parametrize("text", ["", "no json here", '{"ok": true}', "{broken"])
def test_no_doctor_report_is_none(text: str) -> None:
    assert fm.doctor_report(text) is None


def test_a_doctor_that_crashes_after_a_clean_report_fails(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, codes={"doctor": 2}))
    doctor = next(s for s in record.steps if s.id == "doctor")
    assert (doctor.status, doctor.note) == ("failed", "benchtop doctor exited 2")


def test_a_doctor_that_times_out_stays_timed_out(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, codes={"doctor": None}))
    assert statuses(record)["doctor"] == "timed out"
    assert not record.ok


def test_the_record_is_written_after_every_step(tmp_path: Path) -> None:
    class Killed(FakeMachine):
        def __call__(
            self, argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float, log: Path
        ) -> tuple[int | None, float]:
            if log.stem == "p1":
                raise KeyboardInterrupt  # CI's time limit, as far as the record can tell
            return super().__call__(argv, cwd, env, timeout_s, log)

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, Killed(tmp_path))
    data = json.loads((tmp_path / "record" / "fresh-machine.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in data["steps"]] == ["install", "version", "doctor", "first-grade", "p0"]
    assert data["within_budget"] is True


def test_a_slow_quickstart_misses_the_budget(tmp_path: Path) -> None:
    record = run(tmp_path, FakeMachine(tmp_path, seconds=250.0))
    assert set(statuses(record).values()) == {"passed"}
    assert record.quickstart_seconds == 750.0
    assert not record.within_budget
    assert not record.ok
    assert json.loads((tmp_path / "record" / "fresh-machine.json").read_text())["within_budget"] is False


# --- Running real commands ---


def test_run_command_logs_the_output_and_times_it(tmp_path: Path) -> None:
    log = tmp_path / "x.log"
    code, seconds = fm.run_command([sys.executable, "-c", "print('hello')"], tmp_path, {}, 60, log)
    assert code == 0
    assert seconds >= 0
    assert log.read_text(encoding="utf-8") == "hello\n"
    code, _ = fm.run_command([sys.executable, "-c", "raise SystemExit(3)"], tmp_path, {}, 60, log)
    assert code == 3


def test_run_command_reports_a_missing_program_and_a_timeout(tmp_path: Path) -> None:
    log = tmp_path / "x.log"
    code, _ = fm.run_command(["no-such-program-anywhere"], tmp_path, {}, 60, log)
    assert code == 127
    assert log.read_text(encoding="utf-8").startswith("no-such-program-anywhere: ")
    code, _ = fm.run_command([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, {}, 0.5, log)
    assert code is None


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_a_timeout_stops_everything_the_command_started(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    code, _ = fm.run_command([sys.executable, "-c", script], tmp_path, {}, 3, tmp_path / "x.log")
    assert code is None
    grandchild = int(pid_file.read_text(encoding="utf-8"))
    for _ in range(50):  # the kill is asynchronous; once reaped, the process is gone
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the grandchild outlived the timeout")


def test_main_refuses_a_folder_that_is_not_a_clone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        fm.main(["--record", str(tmp_path / "r"), "--workdir", str(tmp_path)])
    assert "is not a Benchtop Lab clone" in capsys.readouterr().err


def test_main_refuses_to_clone_into_a_folder_that_is_not_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        fm.main(["--record", str(tmp_path / "r"), "--workdir", str(tmp_path), "--source", "file:///src"])
    assert "is not empty" in capsys.readouterr().err


def test_main_returns_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "uv.lock").write_text("", encoding="utf-8")
    fake = FakeMachine(tmp_path)
    monkeypatch.setattr(fm, "run_command", fake)
    assert fm.main(["--record", str(tmp_path / "r"), "--workdir", str(tmp_path)]) == 0
    fake.level = "fail"
    assert fm.main(["--record", str(tmp_path / "r"), "--workdir", str(tmp_path)]) == 1


# --- The workflow ---


@pytest.fixture
def workflow() -> dict[Any, Any]:
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_the_workflow_runs_nightly_by_hand_and_on_changes_to_the_run(workflow: dict[Any, Any]) -> None:
    events: dict[str, Any] = workflow.get("on", workflow.get(True)) or {}
    assert re.fullmatch(r"\d+ \d+ \* \* \*", events["schedule"][0]["cron"])
    assert "workflow_dispatch" in events
    assert set(events["pull_request"]["paths"]) >= {
        ".github/workflows/fresh-machine.yml",
        "docker/fresh-machine/**",
        "tools/fresh_machine.py",
        "docs/start/install.md",
    }


def test_ubuntu_runs_the_clean_image_with_the_checkout_read_only(workflow: dict[Any, Any]) -> None:
    job = workflow["jobs"]["ubuntu"]
    assert job["runs-on"] == "ubuntu-latest"
    script = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "docker build --pull --tag benchtop-fresh docker/fresh-machine" in script
    assert '"$GITHUB_WORKSPACE:/src:ro"' in script
    assert "--allow-no-render" not in script
    assert "--allow-no-render" not in DOCKERFILE
    assert "/src/tools/fresh_machine.py" in DOCKERFILE
    assert '"file:///src"' in DOCKERFILE


def test_macos_installs_uv_without_a_cache_and_may_lack_only_rendering(workflow: dict[Any, Any]) -> None:
    job = workflow["jobs"]["macos"]
    assert job["runs-on"] == "macos-latest"
    uv = next(s for s in job["steps"] if "setup-uv" in str(s.get("uses")))
    assert uv["with"]["enable-cache"] is False
    assert not any("actions/setup" in str(s.get("uses")) for s in job["steps"])
    script = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "uv run --no-project --python 3.12 tools/fresh_machine.py" in script
    assert "--allow-no-render" in script
    run_step = next(s for s in job["steps"] if "fresh_machine.py" in str(s.get("run")))
    assert run_step["env"]["UV_PYTHON_PREFERENCE"] == "only-managed"


@pytest.mark.parametrize("job", ["ubuntu", "macos"])
def test_both_jobs_publish_the_summary_keep_the_record_and_fail_on_a_failed_run(
    workflow: dict[Any, Any], job: str
) -> None:
    steps = workflow["jobs"][job]["steps"]
    script = "\n".join(str(s.get("run", "")) for s in steps)
    assert 'fresh-machine.md" >> "$GITHUB_STEP_SUMMARY"' in script
    assert 'exit "$status"' in script
    upload = next(s for s in steps if "upload-artifact" in str(s.get("uses")))
    assert upload["if"] == "always()"
