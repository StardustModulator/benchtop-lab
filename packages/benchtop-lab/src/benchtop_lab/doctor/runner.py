# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure this machine and run every `benchtop doctor` check.

All I/O lives here. Each fact comes from a probe on a `Probes` object, so tests swap the machine for
fakes; the judgement of each fact is a pure function in `benchtop_lab.doctor.checks`.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Final, Literal

import psutil

from benchtop_core.compat import HubLogin, LeRobotVersion, TorchInfo, hub_login, lerobot_version, torch_info
from benchtop_core.fingerprint import EnvironmentFingerprint, collect_fingerprint
from benchtop_lab.doctor.checks import (
    SYNC,
    CheckResult,
    DoctorReport,
    RenderOutcome,
    Status,
    check_cpu,
    check_disk,
    check_ffmpeg,
    check_hub_login,
    check_lerobot,
    check_mujoco,
    check_os,
    check_python,
    check_ram,
    check_render,
    check_torch,
)

__all__ = ["Probes", "render_in_subprocess", "run_checks"]

FALLBACK_BACKENDS: Final = ("egl", "osmesa")
RENDER_TIMEOUT_S: Final = 60.0


def _first_line(error: BaseException) -> str:
    text = str(error).strip()
    return text.splitlines()[0] if text else type(error).__name__


def _python_version() -> tuple[int, int, int]:
    return (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)


def _ram_gb() -> float:
    return float(psutil.virtual_memory().total) / 2**30


def _disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def _mujoco_version() -> str:
    return metadata.version("mujoco")


def _fingerprint(cwd: Path, env: Mapping[str, str]) -> EnvironmentFingerprint:
    return collect_fingerprint(cwd=cwd, env=env)


def render_in_subprocess(backend: str | None, env: Mapping[str, str] | None = None) -> RenderOutcome:
    """Render the test scene in a child process with the given `MUJOCO_GL` backend.

    Args:
        backend: Value for `MUJOCO_GL`; `None` leaves MuJoCo's platform default.
        env: Base environment. Defaults to `os.environ`.

    Returns:
        Whether a non-blank image was rendered, and the first line of the error otherwise.
    """
    child_env = dict(os.environ if env is None else env)
    child_env.pop("MUJOCO_GL", None)
    if backend:
        child_env["MUJOCO_GL"] = backend
    command = [sys.executable, "-m", "benchtop_lab.doctor.render_probe"]
    try:
        done = subprocess.run(
            command, env=child_env, capture_output=True, text=True, check=False, timeout=RENDER_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return RenderOutcome(ok=False, detail=f"no image after {RENDER_TIMEOUT_S:.0f} s")
    except OSError as error:
        return RenderOutcome(ok=False, detail=_first_line(error))
    lines = done.stdout.strip().splitlines()
    try:
        result = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        result = None
    if not isinstance(result, dict):
        return RenderOutcome(ok=False, detail=f"the renderer stopped with exit code {done.returncode}")
    if result.get("ok") is True and done.returncode == 0:
        return RenderOutcome(ok=True, detail="rendered")
    if "error" in result:
        stage: Literal["import", "render"] = "import" if result.get("stage") == "import" else "render"
        return RenderOutcome(ok=False, detail=str(result["error"]), stage=stage)
    return RenderOutcome(ok=False, detail="the image was blank or had the wrong shape")


@dataclass(frozen=True, slots=True)
class Probes:
    """Where the checks get their facts. Tests replace individual probes with fakes.

    Attributes:
        env: The environment (`MUJOCO_GL` is read from it).
        cwd: The folder whose disk space and git commit are reported.
        python_version: Returns the running Python version.
        system: Returns the OS name (`Linux`, `Darwin`, `Windows`).
        release: Returns the OS release.
        machine: Returns the CPU architecture.
        cpu_count: Returns the logical CPU count, or `None`.
        ram_gb: Returns installed memory in GiB.
        disk_free_gb: Returns free space in GiB for a folder.
        mujoco_version: Returns the installed MuJoCo version from the package metadata; raises if it is
            missing. Importing MuJoCo is left to `render`, because the import reads `MUJOCO_GL`.
        render: Imports MuJoCo and renders the test scene with a `MUJOCO_GL` backend, in a child process.
        lerobot: Returns the installed LeRobot version and range.
        which: Finds an executable on `PATH`.
        torch: Returns PyTorch facts; raises if PyTorch cannot be imported.
        hub_login: Returns the Hugging Face login state; raises if `huggingface_hub` is missing.
        fingerprint: Collects the environment fingerprint for a folder and an environment.
    """

    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    cwd: Path = field(default_factory=Path.cwd)
    python_version: Callable[[], tuple[int, int, int]] = _python_version
    system: Callable[[], str] = platform.system
    release: Callable[[], str] = platform.release
    machine: Callable[[], str] = platform.machine
    cpu_count: Callable[[], int | None] = os.cpu_count
    ram_gb: Callable[[], float] = _ram_gb
    disk_free_gb: Callable[[Path], float] = _disk_free_gb
    mujoco_version: Callable[[], str] = _mujoco_version
    render: Callable[[str | None], RenderOutcome] = render_in_subprocess
    lerobot: Callable[[], LeRobotVersion] = lerobot_version
    which: Callable[[str], str | None] = shutil.which
    torch: Callable[[], TorchInfo] = torch_info
    hub_login: Callable[[], HubLogin] = hub_login
    fingerprint: Callable[[Path, Mapping[str, str]], EnvironmentFingerprint] = _fingerprint


def _not_rendered(reason: str, fix: str) -> CheckResult:
    return CheckResult(
        id="mujoco-render",
        title="Offscreen rendering",
        status=Status.FAIL,
        required=True,
        summary=f"not tried because {reason}",
        fix=fix,
    )


def _is_mujoco_import_failure(outcome: RenderOutcome) -> bool:
    """Whether the probe failed to import MuJoCo itself (an invalid `MUJOCO_GL` is a rendering problem)."""
    return not outcome.ok and outcome.stage == "import" and "MUJOCO_GL" not in outcome.detail


def _mujoco_and_render(probes: Probes, system: str) -> tuple[CheckResult, CheckResult]:
    try:
        version = probes.mujoco_version()
    except (ImportError, metadata.PackageNotFoundError, OSError) as error:
        return check_mujoco(None, _first_line(error)), _not_rendered("MuJoCo is missing", SYNC)
    backend = probes.env.get("MUJOCO_GL") or None
    outcome = probes.render(backend)
    if _is_mujoco_import_failure(outcome):
        mujoco = check_mujoco(version, outcome.detail)
        return mujoco, _not_rendered("MuJoCo cannot be imported", mujoco.fix or SYNC)
    fallback: str | None = None
    if not outcome.ok and system == "Linux":
        candidates = (name for name in FALLBACK_BACKENDS if name != backend)
        fallback = next((name for name in candidates if probes.render(name).ok), None)
    return check_mujoco(version), check_render(backend, outcome, fallback, system)


def run_checks(probes: Probes | None = None) -> DoctorReport:
    """Run every check and collect the report.

    Args:
        probes: Where to read the machine's facts from. Defaults to the real machine.

    Returns:
        The report, with one result per check in display order. `ok` is `False` when a required check failed.
    """
    probes = probes or Probes()
    system = probes.system()
    mujoco_result, render_result = _mujoco_and_render(probes, system)
    try:
        torch_result = check_torch(probes.torch())
    except (ImportError, OSError, RuntimeError) as error:
        torch_result = check_torch(None, _first_line(error))
    try:
        login: HubLogin | None = probes.hub_login()
    except (ImportError, OSError):
        login = None
    results = (
        check_python(probes.python_version()),
        check_os(system, probes.release(), probes.machine()),
        check_cpu(probes.cpu_count()),
        check_ram(probes.ram_gb()),
        check_disk(probes.disk_free_gb(probes.cwd)),
        mujoco_result,
        render_result,
        check_lerobot(probes.lerobot()),
        torch_result,
        check_ffmpeg(probes.which("ffmpeg"), system),
        check_hub_login(login),
    )
    ok = not any(result.required and result.status is Status.FAIL for result in results)
    return DoctorReport(ok=ok, results=results, fingerprint=probes.fingerprint(probes.cwd, probes.env))
