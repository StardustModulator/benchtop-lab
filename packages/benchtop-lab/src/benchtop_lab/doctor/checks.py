# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The checks behind `benchtop doctor`.

Each `check_*` function is pure: it turns a measured fact into a `CheckResult` with a one-line finding and,
when something is wrong, the command that fixes it. Measuring the facts is `benchtop_lab.doctor.runner`'s job.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from benchtop_core.compat import HubLogin, LeRobotVersion, TorchInfo
from benchtop_core.fingerprint import EnvironmentFingerprint

__all__ = [
    "SYNC",
    "CheckResult",
    "DoctorReport",
    "RenderOutcome",
    "Status",
    "check_cpu",
    "check_disk",
    "check_ffmpeg",
    "check_hub_login",
    "check_lerobot",
    "check_mujoco",
    "check_os",
    "check_python",
    "check_ram",
    "check_render",
    "check_torch",
    "clip",
]

SYNC: Final = "uv sync --all-packages --all-groups"
MIN_PYTHON: Final = (3, 12)
TESTED_PYTHON: Final = ((3, 12), (3, 13))
GOOD_CPUS: Final = 4
# Memory and disk are measured in GiB. A machine sold as "8 GB" reports about 7.6 GiB (firmware and the GPU
# reserve some), so the comfortable threshold sits below 8.
GOOD_RAM_GIB: Final = 7.0
GOOD_DISK_GIB: Final = 10.0
MIN_DISK_GIB: Final = 2.0
MUJOCO_MAJOR: Final = 4
MAX_ERROR_CHARS: Final = 100
GL_PACKAGES: Final = "sudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0 libosmesa6"
"""Offscreen OpenGL on Debian and Ubuntu. `libopengl0` is the GL library PyOpenGL loads for EGL; minimal
images (containers, servers) lack it, and MuJoCo then fails to import under `MUJOCO_GL=egl` (S63)."""
GL_LOAD_ERROR: Final = re.compile(r"glGetError|OpenGL|libGL|libEGL|libOSMesa", re.IGNORECASE)


class Status(StrEnum):
    """Outcome of one check."""

    PASS = "pass"  # noqa: S105  (a status word, not a password)
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


class CheckResult(BaseModel):
    """The outcome of one check.

    Attributes:
        id: Stable identifier, e.g. `mujoco-render`.
        title: Short name shown in the table.
        status: `pass`, `warn`, `fail` or `skip` (an optional feature that is not set up).
        required: Whether a failure of this check makes `benchtop doctor` exit with an error.
        summary: What was found, in one line.
        fix: The next command to run or step to take; `None` when nothing needs doing.
        detail: The full error message when `summary` quotes a shortened one; `None` otherwise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    title: str
    status: Status
    required: bool
    summary: str
    fix: str | None = None
    detail: str | None = None


class DoctorReport(BaseModel):
    """Everything `benchtop doctor` found; this is the `--json` output.

    Attributes:
        schema_version: Version of this model.
        ok: `True` when no required check failed.
        results: One entry per check, in display order.
        fingerprint: The environment fingerprint of this machine.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    ok: bool
    results: tuple[CheckResult, ...]
    fingerprint: EnvironmentFingerprint

    def count(self, status: Status) -> int:
        """Number of checks with the given status."""
        return sum(result.status is status for result in self.results)

    @property
    def exit_code(self) -> int:
        """`0` when the machine is ready, `1` when a required check failed."""
        return 0 if self.ok else 1


@dataclass(frozen=True, slots=True)
class RenderOutcome:
    """Result of one offscreen render attempt.

    Attributes:
        ok: A non-blank 64 by 64 RGB image was produced.
        detail: The first line of the error, or a description of the image.
        stage: Where a failure happened: `import` (MuJoCo could not be imported) or `render`.
    """

    ok: bool
    detail: str
    stage: Literal["import", "render"] = "render"


def _pass(check: str, title: str, summary: str, *, required: bool) -> CheckResult:
    return CheckResult(id=check, title=title, status=Status.PASS, required=required, summary=summary)


def _problem(
    check: str,
    title: str,
    status: Status,
    summary: str,
    fix: str,
    *,
    required: bool,
    detail: str | None = None,
) -> CheckResult:
    return CheckResult(
        id=check, title=title, status=status, required=required, summary=summary, fix=fix, detail=detail
    )


def clip(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    """Shorten an error message for the table, ending with an ellipsis when it was cut."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\N{HORIZONTAL ELLIPSIS}"


def _detail(text: str | None) -> str | None:
    """The full message, kept only when the summary shows a shortened one."""
    return text if text is not None and clip(text) != text else None


def check_python(version: tuple[int, int, int]) -> CheckResult:
    """Python must be 3.12 or newer; 3.12 and 3.13 are the tested versions."""
    text = ".".join(str(part) for part in version)
    if version[:2] < MIN_PYTHON:
        fix = f"uv python install 3.12 && {SYNC}"
        return _problem(
            "python", "Python", Status.FAIL, f"{text}; Benchtop Lab needs 3.12 or newer", fix, required=True
        )
    if version[:2] not in TESTED_PYTHON:
        return _problem(
            "python",
            "Python",
            Status.WARN,
            f"{text}; untested (CI covers 3.12 and 3.13)",
            f"if something breaks: uv python install 3.12 && {SYNC}",
            required=True,
        )
    return _pass("python", "Python", text, required=True)


def check_os(system: str, release: str, machine: str) -> CheckResult:
    """Linux and macOS are tested; Windows works best through WSL 2."""
    summary = f"{system} {release} ({machine})".strip()
    if system in {"Linux", "Darwin"}:
        return _pass("os", "Operating system", summary, required=False)
    if system == "Windows":
        fix = "use WSL 2 (run: wsl --install) and install Benchtop Lab inside it"
        return _problem(
            "os",
            "Operating system",
            Status.WARN,
            f"{summary}; native Windows is untested",
            fix,
            required=False,
        )
    return _problem(
        "os",
        "Operating system",
        Status.WARN,
        f"{summary}; untested platform",
        "use Linux, macOS or WSL 2 if you hit problems",
        required=False,
    )


def check_cpu(count: int | None) -> CheckResult:
    """Four or more logical CPUs keep CPU training and parallel evaluation comfortable."""
    if count is None:
        return _problem(
            "cpu",
            "CPU",
            Status.WARN,
            "could not count CPUs",
            "nothing to do if the machine feels fast",
            required=False,
        )
    if count < GOOD_CPUS:
        return _problem(
            "cpu",
            "CPU",
            Status.WARN,
            f"{count} logical CPUs; training and evaluation will be slow",
            "use the Colab or Kaggle notebooks for the training steps",
            required=False,
        )
    return _pass("cpu", "CPU", f"{count} logical CPUs", required=False)


def check_ram(total_gib: float) -> CheckResult:
    """An 8 GB machine (about 7.6 GiB usable) or more is comfortable; less works with care."""
    if total_gib < GOOD_RAM_GIB:
        return _problem(
            "ram",
            "Memory",
            Status.WARN,
            f"{total_gib:.1f} GiB; less than a typical 8 GB machine",
            "close other applications while training, or train in a Colab or Kaggle notebook",
            required=False,
        )
    return _pass("ram", "Memory", f"{total_gib:.1f} GiB", required=False)


def check_disk(free_gib: float | None) -> CheckResult:
    """Datasets, checkpoints and videos need free disk space where the command runs.

    The folder itself is not named: learners paste this output into issues, and paths often hold a user name.
    """
    where = "free in the current folder"
    if free_gib is None:
        return _problem(
            "disk",
            "Disk space",
            Status.WARN,
            "could not measure free space (the current folder may have been deleted)",
            "cd into your project folder, then run: benchtop doctor",
            required=True,
        )
    if free_gib < MIN_DISK_GIB:
        return _problem(
            "disk",
            "Disk space",
            Status.FAIL,
            f"{free_gib:.1f} GiB {where}; datasets and checkpoints will not fit",
            "free at least 10 GiB (clear old runs with: rm -r outputs/, or run: uv cache clean)",
            required=True,
        )
    if free_gib < GOOD_DISK_GIB:
        return _problem(
            "disk",
            "Disk space",
            Status.WARN,
            f"{free_gib:.1f} GiB {where}; less than the recommended 10 GiB",
            "free some space before recording datasets or training",
            required=True,
        )
    return _pass("disk", "Disk space", f"{free_gib:.1f} GiB {where}", required=True)


def check_mujoco(version: str | None, error: str | None = None, system: str = "") -> CheckResult:
    """MuJoCo must be installed, import, and be a 4.x release.

    Args:
        version: The installed version from the package metadata, or `None` when MuJoCo is not installed.
        error: Why MuJoCo could not be imported, if it could not.
        system: `platform.system()`; on Linux an import that fails loading OpenGL points to the GL packages.
    """
    if version is None:
        return _problem(
            "mujoco",
            "MuJoCo",
            Status.FAIL,
            f"not installed ({clip(error or 'package not found')})",
            SYNC,
            required=True,
            detail=_detail(error),
        )
    if error is not None:
        return _problem(
            "mujoco",
            "MuJoCo",
            Status.FAIL,
            f"{version} is installed but cannot be imported ({clip(error)})",
            GL_PACKAGES
            if system == "Linux" and GL_LOAD_ERROR.search(error)
            else f"{SYNC} --reinstall-package mujoco",
            required=True,
            detail=_detail(error),
        )
    if version.split(".")[0] != str(MUJOCO_MAJOR):
        return _problem(
            "mujoco",
            "MuJoCo",
            Status.WARN,
            f"{version}; Benchtop Lab is tested with 4.x",
            SYNC,
            required=True,
        )
    return _pass("mujoco", "MuJoCo", version, required=True)


def check_render(
    backend: str | None, outcome: RenderOutcome, working_fallback: str | None, system: str
) -> CheckResult:
    """A 64 by 64 test scene must render offscreen with the active `MUJOCO_GL` backend."""
    active = f"MUJOCO_GL={backend}" if backend else "MUJOCO_GL unset (platform default)"
    title = "Offscreen rendering"
    if outcome.ok:
        rendered = f"{active}; 64\u00d764 test scene rendered"  # U+00D7, the multiplication sign
        return _pass("mujoco-render", title, rendered, required=True)
    summary = f"{active} failed ({clip(outcome.detail)})"
    if "PYOPENGL_PLATFORM" in outcome.detail:
        fix = "unset PYOPENGL_PLATFORM   (it conflicts with MUJOCO_GL; MuJoCo sets it itself)"
    elif working_fallback is not None:
        fix = f"export MUJOCO_GL={working_fallback}   (this backend works on this machine)"
    elif system == "Linux":
        fix = f"{GL_PACKAGES} && export MUJOCO_GL=egl"
    elif system == "Darwin" and backend:
        fix = "unset MUJOCO_GL   (macOS uses its own OpenGL)"
    elif system == "Darwin":
        fix = f"{SYNC}, then run: benchtop doctor   (macOS rendering needs no extra packages)"
    else:
        fix = "update the graphics driver, or use WSL 2 with: export MUJOCO_GL=egl"
    return _problem(
        "mujoco-render", title, Status.FAIL, summary, fix, required=True, detail=_detail(outcome.detail)
    )


def check_lerobot(found: LeRobotVersion, import_error: str | None = None) -> CheckResult:
    """LeRobot must be installed, inside the supported range, and import.

    Args:
        found: The installed version and the supported range.
        import_error: Why `lerobot.datasets` could not be imported, if it could not.
    """
    if found.installed is None:
        return _problem("lerobot", "LeRobot", Status.FAIL, "not installed", SYNC, required=True)
    if not found.supported:
        return _problem(
            "lerobot",
            "LeRobot",
            Status.FAIL,
            f"{found.installed}; Benchtop Lab supports lerobot{found.required}",
            SYNC,
            required=True,
        )
    if import_error is not None:
        return _problem(
            "lerobot",
            "LeRobot",
            Status.FAIL,
            f"{found.installed} is installed but cannot be imported ({clip(import_error)})",
            f"{SYNC} --reinstall-package lerobot",
            required=True,
            detail=_detail(import_error),
        )
    return _pass("lerobot", "LeRobot", f"{found.installed} (supported: {found.required})", required=True)


def check_ffmpeg(path: str | None, system: str) -> CheckResult:
    """The `ffmpeg` command is optional: LeRobot encodes video through its bundled PyAV."""
    if path is None:
        install = "brew install ffmpeg" if system == "Darwin" else "sudo apt-get install -y ffmpeg"
        return _problem(
            "ffmpeg",
            "ffmpeg",
            Status.WARN,
            "command not found; datasets still work, some video tools will not",
            install,
            required=False,
        )
    return _pass("ffmpeg", "ffmpeg", "available", required=False)


def check_torch(info: TorchInfo | None, error: str | None = None) -> CheckResult:
    """PyTorch must import; any device is fine because the curriculum is CPU-first (ADR-005)."""
    if info is None:
        return _problem(
            "torch",
            "PyTorch",
            Status.FAIL,
            f"cannot be imported ({clip(error or 'not installed')})",
            f"{SYNC} --reinstall-package torch",
            required=True,
            detail=_detail(error),
        )
    if info.cuda_available:
        device = f"CUDA ({info.cuda_device or 'GPU'})"
    elif info.mps_available:
        device = "MPS (Apple GPU)"
    else:
        device = "CPU (no GPU found; the core projects are sized for CPU)"
    return _pass("torch", "PyTorch", f"{info.version}; device: {device}", required=True)


def check_hub_login(login: HubLogin | None) -> CheckResult:
    """A Hugging Face login is optional; only its presence is reported, never the token."""
    title = "Hugging Face login"
    if login is not None and login.logged_in:
        return _pass("hf-login", title, "token found (not shown)", required=False)
    return CheckResult(
        id="hf-login",
        title=title,
        status=Status.SKIP,
        required=False,
        summary="not logged in; optional, public datasets and models need no account",
        fix="only for private or gated repositories: hf auth login",
    )
