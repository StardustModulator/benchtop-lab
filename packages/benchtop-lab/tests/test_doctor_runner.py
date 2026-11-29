# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`run_checks` with every probe faked, the render subprocess protocol, and the probe itself.

The machine is replaced by `Probes` fakes, so each test states exactly one fact that differs from a healthy
machine and checks the report and the exit code that follow from it.
"""

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from benchtop_core.compat import HubLogin, LeRobotVersion
from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_lab.doctor import render_probe, runner
from benchtop_lab.doctor.checks import SYNC, DoctorReport, RenderOutcome, Status
from benchtop_lab.doctor.runner import Probes, render_in_subprocess, run_checks

CHECK_ORDER = (
    "python",
    "os",
    "cpu",
    "ram",
    "disk",
    "mujoco",
    "mujoco-render",
    "lerobot",
    "torch",
    "ffmpeg",
    "hf-login",
)
RENDERED = RenderOutcome(ok=True, detail="rendered")
TIMED_OUT = RenderOutcome(ok=False, detail="no image after 60 s")
ProbeFactory = Callable[..., Probes]  # the `healthy` fixture from conftest.py


def by_id(report: DoctorReport) -> dict[str, Any]:
    return {result.id: result for result in report.results}


def raises(error: BaseException) -> Callable[..., Any]:
    def probe(*_args: object) -> Any:
        raise error

    return probe


def renders_with(
    working: set[str | None], calls: list[str | None]
) -> Callable[[str | None, bool], RenderOutcome]:
    """A render probe that succeeds only for the given backends and records every backend it was asked for.

    Only the first attempt (the learner's own setting) runs in the unmodified environment.
    """

    def render(backend: str | None, fallback: bool) -> RenderOutcome:
        assert fallback == bool(calls)
        calls.append(backend)
        if backend in working:
            return RENDERED
        return RenderOutcome(ok=False, detail=f"{backend or 'glfw'} is not available")

    return render


# --- the report as a whole


def test_healthy_machine_is_ready(healthy: ProbeFactory) -> None:
    report = run_checks(healthy())
    assert report.ok
    assert report.exit_code == 0
    assert tuple(result.id for result in report.results) == CHECK_ORDER
    assert report.count(Status.PASS) == len(CHECK_ORDER)
    assert report.fingerprint == healthy().fingerprint(Path(), {})


def test_report_round_trips_through_json(healthy: ProbeFactory) -> None:
    report = run_checks(healthy())
    restored = DoctorReport.model_validate_json(report.model_dump_json())
    assert restored == report
    assert json.loads(report.model_dump_json())["schema_version"] == 1


def test_fingerprint_is_collected_for_the_probed_folder_and_environment(healthy: ProbeFactory) -> None:
    seen: list[tuple[Path, Mapping[str, str]]] = []

    fake = healthy().fingerprint

    def fingerprint(cwd: Path, env: Mapping[str, str]) -> EnvironmentFingerprint:
        seen.append((cwd, env))
        return fake(cwd, env)

    env = {"MUJOCO_GL": "egl"}
    run_checks(healthy(fingerprint=fingerprint, env=env, cwd=Path("/data")))
    assert seen == [(Path("/data"), env)]


@pytest.mark.parametrize(
    ("overrides", "check"),
    [
        ({"python_version": lambda: (3, 11, 9)}, "python"),
        ({"disk_free_gib": lambda _path: 0.5}, "disk"),
        (
            {"lerobot": lambda: LeRobotVersion(installed=None, required=">=0.7,<0.8", supported=False)},
            "lerobot",
        ),
        (
            {"lerobot": lambda: LeRobotVersion(installed="0.8.1", required=">=0.7,<0.8", supported=False)},
            "lerobot",
        ),
        ({"torch": raises(ImportError("No module named 'torch'"))}, "torch"),
        ({"torch": raises(OSError("libtorch_cpu.so: cannot open shared object file"))}, "torch"),
        ({"torch": raises(RuntimeError("CUDA driver initialization failed"))}, "torch"),
        (
            {"render": lambda _backend, _fallback: RenderOutcome(ok=False, detail="no image after 60 s")},
            "mujoco-render",
        ),
    ],
)
def test_a_required_failure_makes_the_machine_not_ready(
    healthy: ProbeFactory, overrides: dict[str, Any], check: str
) -> None:
    report = run_checks(healthy(**overrides))
    assert not report.ok
    assert report.exit_code == 1
    failed = by_id(report)[check]
    assert failed.status is Status.FAIL
    assert failed.required
    assert failed.fix
    assert [result.id for result in report.results if result.status is Status.FAIL] == [check]


@pytest.mark.parametrize(
    ("overrides", "check", "status"),
    [
        ({"system": lambda: "Windows"}, "os", Status.WARN),
        ({"cpu_count": lambda: 2}, "cpu", Status.WARN),
        ({"cpu_count": lambda: None}, "cpu", Status.WARN),
        ({"ram_gib": lambda: 3.5}, "ram", Status.WARN),
        ({"which": lambda _name: None}, "ffmpeg", Status.WARN),
        ({"hub_login": lambda: HubLogin(logged_in=False)}, "hf-login", Status.SKIP),
        ({"hub_login": raises(ImportError("No module named 'huggingface_hub'"))}, "hf-login", Status.SKIP),
        ({"hub_login": raises(OSError("token file unreadable"))}, "hf-login", Status.SKIP),
        ({"python_version": lambda: (3, 14, 0)}, "python", Status.WARN),
        ({"disk_free_gib": lambda _path: 5.0}, "disk", Status.WARN),
        ({"mujoco_version": lambda: "3.3.2"}, "mujoco", Status.WARN),
    ],
)
def test_warnings_and_optional_checks_never_change_the_exit_code(
    healthy: ProbeFactory, overrides: dict[str, Any], check: str, status: Status
) -> None:
    report = run_checks(healthy(**overrides))
    assert report.ok
    assert report.exit_code == 0
    assert by_id(report)[check].status is status


def test_disk_space_is_measured_in_the_probed_folder(healthy: ProbeFactory) -> None:
    asked: list[Path] = []

    def disk_free_gib(path: Path) -> float:
        asked.append(path)
        return 50.0

    run_checks(healthy(disk_free_gib=disk_free_gib, cwd=Path("/data")))
    assert asked == [Path("/data")]


# --- MuJoCo and the render fallback


def test_missing_mujoco_fails_both_checks_without_rendering(healthy: ProbeFactory) -> None:
    calls: list[str | None] = []
    report = run_checks(
        healthy(
            mujoco_version=raises(ImportError("No package metadata was found for mujoco")),
            render=renders_with({None}, calls),
        )
    )
    results = by_id(report)
    assert results["mujoco"].status is Status.FAIL
    assert results["mujoco"].summary.startswith("not installed")
    assert results["mujoco-render"].status is Status.FAIL
    assert results["mujoco-render"].summary == "not tried because MuJoCo is missing"
    assert calls == []
    assert report.exit_code == 1


def test_mujoco_that_cannot_be_imported_is_a_mujoco_failure_not_a_render_failure(
    healthy: ProbeFactory,
) -> None:
    broken = RenderOutcome(ok=False, detail="ImportError: libmujoco.so.4: cannot open", stage="import")
    report = run_checks(healthy(render=lambda _backend, _fallback: broken))
    results = by_id(report)
    assert results["mujoco"].status is Status.FAIL
    assert results["mujoco"].fix == f"{SYNC} --reinstall-package mujoco"
    assert results["mujoco-render"].summary == "not tried because MuJoCo cannot be imported"
    assert results["mujoco-render"].fix == results["mujoco"].fix


def test_an_invalid_mujoco_gl_value_is_a_render_failure_with_a_working_backend(healthy: ProbeFactory) -> None:
    """MuJoCo rejects an unknown `MUJOCO_GL` at import; the fix is to change it, not to reinstall."""
    invalid = RenderOutcome(
        ok=False,
        detail="RuntimeError: invalid value for environment variable MUJOCO_GL: egll",
        stage="import",
    )

    def render(backend: str | None, _fallback: bool) -> RenderOutcome:
        return invalid if backend == "egll" else RENDERED

    report = run_checks(healthy(env={"MUJOCO_GL": "egll"}, render=render))
    results = by_id(report)
    assert results["mujoco"].status is Status.PASS
    assert results["mujoco-render"].status is Status.FAIL
    assert results["mujoco-render"].summary.startswith("MUJOCO_GL=egll failed")
    assert results["mujoco-render"].fix is not None
    assert results["mujoco-render"].fix.startswith("export MUJOCO_GL=egl ")


def test_linux_render_failure_tries_egl_then_osmesa_and_names_the_one_that_works(
    healthy: ProbeFactory,
) -> None:
    calls: list[str | None] = []
    report = run_checks(healthy(render=renders_with({"osmesa"}, calls)))
    assert calls == [None, "egl", "osmesa"]
    render = by_id(report)["mujoco-render"]
    assert render.fix is not None
    assert render.fix.startswith("export MUJOCO_GL=osmesa")
    assert not report.ok


def test_the_failing_backend_is_not_retried_as_a_fallback(healthy: ProbeFactory) -> None:
    calls: list[str | None] = []
    run_checks(healthy(env={"MUJOCO_GL": "egl"}, render=renders_with(set(), calls)))
    assert calls == ["egl", "osmesa"]


def test_an_empty_mujoco_gl_means_the_platform_default(healthy: ProbeFactory) -> None:
    calls: list[str | None] = []
    report = run_checks(healthy(env={"MUJOCO_GL": ""}, render=renders_with({None}, calls)))
    assert calls == [None]
    assert by_id(report)["mujoco-render"].summary.startswith("MUJOCO_GL unset (platform default)")


@pytest.mark.parametrize("system", ["Darwin", "Windows"])
def test_no_linux_backends_are_tried_elsewhere(healthy: ProbeFactory, system: str) -> None:
    calls: list[str | None] = []
    report = run_checks(healthy(system=lambda: system, render=renders_with(set(), calls)))
    assert calls == [None]
    assert by_id(report)["mujoco-render"].status is Status.FAIL


# --- the render subprocess protocol


def fake_run(stdout: str, returncode: int, seen: list[dict[str, str]]) -> Callable[..., Any]:
    def run(command: list[str], *, env: dict[str, str], **_kwargs: object) -> Any:
        assert command == [sys.executable, "-P", "-m", "benchtop_lab.doctor.render_probe"]
        seen.append(env)
        return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr="")

    return run


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ('{"ok": true, "stage": "render", "colours": 12}\n', 0, RENDERED),
        ("MuJoCo said hello\n" + '{"ok": true}\n', 0, RENDERED),
        (
            '{"ok": false, "stage": "import", "error": "ImportError: no mujoco"}\n',
            1,
            RenderOutcome(ok=False, detail="ImportError: no mujoco", stage="import"),
        ),
        (
            '{"ok": false, "stage": "render", "error": "GLError: no context"}\n',
            1,
            RenderOutcome(ok=False, detail="GLError: no context", stage="render"),
        ),
        (
            '{"ok": false, "error": "older probe without a stage"}\n',
            1,
            RenderOutcome(ok=False, detail="older probe without a stage", stage="render"),
        ),
        (
            '{"ok": false, "colours": 1}\n',
            1,
            RenderOutcome(ok=False, detail="the image was blank or had the wrong shape"),
        ),
        ('{"ok": true}\n', 1, RenderOutcome(ok=False, detail="the image was blank or had the wrong shape")),
        ("", -11, RenderOutcome(ok=False, detail="the renderer stopped with exit code -11")),
        (
            "Segmentation fault\n",
            139,
            RenderOutcome(ok=False, detail="the renderer stopped with exit code 139"),
        ),
        ("[1, 2]\n", 0, RenderOutcome(ok=False, detail="the renderer stopped with exit code 0")),
    ],
)
def test_render_in_subprocess_reads_the_last_json_line(
    monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int, expected: RenderOutcome
) -> None:
    monkeypatch.setattr(subprocess, "run", fake_run(stdout, returncode, []))
    assert render_in_subprocess("egl", env={}) == expected


@pytest.mark.parametrize(("backend", "expected"), [("osmesa", "osmesa"), (None, None)])
def test_render_in_subprocess_sets_or_clears_mujoco_gl(
    monkeypatch: pytest.MonkeyPatch, backend: str | None, expected: str | None
) -> None:
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(subprocess, "run", fake_run('{"ok": true}', 0, seen))
    render_in_subprocess(backend, env={"MUJOCO_GL": "glfw", "HOME": "/home/learner"})
    assert seen[0].get("MUJOCO_GL") == expected
    assert seen[0]["HOME"] == "/home/learner"


def test_render_in_subprocess_reports_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(command: list[str], **_kwargs: object) -> Any:
        raise subprocess.TimeoutExpired(command, runner.RENDER_TIMEOUT_S)

    monkeypatch.setattr(subprocess, "run", hang)
    assert render_in_subprocess(None, env={}) == RenderOutcome(ok=False, detail="no image after 60 s")


def test_render_in_subprocess_reports_a_launch_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(command: list[str], **_kwargs: object) -> Any:
        raise PermissionError("Permission denied: 'python'\nsecond line")

    monkeypatch.setattr(subprocess, "run", refuse)
    assert render_in_subprocess(None, env={}) == RenderOutcome(ok=False, detail="Permission denied: 'python'")


def test_default_env_is_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, str]] = []
    monkeypatch.setenv("BENCHTOP_DOCTOR_TEST", "1")
    monkeypatch.setattr(subprocess, "run", fake_run('{"ok": true}', 0, seen))
    render_in_subprocess(None)
    assert seen[0]["BENCHTOP_DOCTOR_TEST"] == "1"


# --- the probe that runs in the child process


def probe_output(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    line = capsys.readouterr().out.strip().splitlines()[-1]
    result: dict[str, Any] = json.loads(line)
    return result


def test_probe_reports_an_import_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "mujoco", None)  # makes `import mujoco` raise ImportError
    assert render_probe.main() == 1
    result = probe_output(capsys)
    assert result["ok"] is False
    assert result["stage"] == "import"
    assert result["error"].startswith("ModuleNotFoundError:") or result["error"].startswith("ImportError:")


def test_probe_reports_a_render_failure_on_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(_mujoco: object) -> dict[str, object]:
        raise RuntimeError("Failed to initialize OpenGL\nwith a traceback-like second line")

    monkeypatch.setattr(render_probe, "render_test_scene", fail)
    assert render_probe.main() == 1
    assert probe_output(capsys) == {
        "ok": False,
        "stage": "render",
        "error": "RuntimeError: Failed to initialize OpenGL",
    }


@pytest.mark.parametrize(
    "image",
    [
        {"shape": [64, 64, 3], "dtype": "uint8", "colours": 1},
        {"shape": [32, 32, 3], "dtype": "uint8", "colours": 9},
        {"shape": [64, 64, 3], "dtype": "float32", "colours": 9},
    ],
)
def test_probe_rejects_a_blank_or_malformed_image(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], image: dict[str, object]
) -> None:
    monkeypatch.setattr(render_probe, "render_test_scene", lambda _mujoco: image)
    assert render_probe.main() == 1
    assert probe_output(capsys)["ok"] is False


@pytest.mark.render
def test_probe_renders_the_real_scene(capsys: pytest.CaptureFixture[str]) -> None:
    import mujoco

    result = render_probe.render_test_scene(mujoco)
    assert result["shape"] == [64, 64, 3]
    assert result["dtype"] == "uint8"
    assert isinstance(result["colours"], int)
    assert result["colours"] > 1


@pytest.mark.render
def test_render_in_subprocess_renders_with_the_active_backend() -> None:
    assert render_in_subprocess(os.environ.get("MUJOCO_GL") or None) == RENDERED


@pytest.mark.slow
def test_run_checks_on_this_machine() -> None:
    """The real probes run end to end and produce a well-formed report (whatever this machine's verdict)."""
    report = run_checks()
    assert tuple(result.id for result in report.results) == CHECK_ORDER
    assert report.ok == (report.exit_code == 0)
    results = by_id(report)
    assert results["python"].status is Status.PASS
    assert results["lerobot"].status is Status.PASS
    assert results["mujoco"].status is Status.PASS


# --- review follow-ups: LeRobot import, disk, GL environment, cwd


def test_lerobot_that_does_not_import_makes_the_machine_not_ready(healthy: ProbeFactory) -> None:
    report = run_checks(healthy(lerobot_import=lambda: "ImportError: No module named 'av'"))
    lerobot = by_id(report)["lerobot"]
    assert lerobot.status is Status.FAIL
    assert "No module named 'av'" in lerobot.summary
    assert report.exit_code == 1


def test_lerobot_import_is_not_tried_for_an_unsupported_version(healthy: ProbeFactory) -> None:
    unsupported = LeRobotVersion(installed="0.6.0", required=">=0.7,<0.8", supported=False)
    report = run_checks(
        healthy(lerobot=lambda: unsupported, lerobot_import=raises(AssertionError("imported")))
    )
    assert by_id(report)["lerobot"].summary.startswith("0.6.0; Benchtop Lab supports")


def test_disk_space_that_cannot_be_measured_is_a_warning(healthy: ProbeFactory) -> None:
    report = run_checks(healthy(disk_free_gib=raises(FileNotFoundError("No such file or directory"))))
    assert by_id(report)["disk"].status is Status.WARN
    assert report.ok


def test_fallback_attempts_drop_pyopengl_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(subprocess, "run", fake_run('{"ok": true}', 0, seen))
    env = {"PYOPENGL_PLATFORM": "osmesa"}
    render_in_subprocess("egl", env=env)
    render_in_subprocess("egl", env=env, clean=True)
    assert seen[0]["PYOPENGL_PLATFORM"] == "osmesa"
    assert "PYOPENGL_PLATFORM" not in seen[1]


def test_default_render_probe_cleans_only_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str | None, bool]] = []

    def record(backend: str | None, env: object = None, *, clean: bool = False) -> RenderOutcome:
        calls.append((backend, clean))
        return RENDERED

    monkeypatch.setattr(runner, "render_in_subprocess", record)
    probes = Probes()
    probes.render(None, False)
    probes.render("egl", True)
    assert calls == [(None, False), ("egl", True)]


def test_a_deleted_current_folder_does_not_crash_the_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "cwd", raises(FileNotFoundError("No such file or directory")))
    assert Probes().cwd == Path()
