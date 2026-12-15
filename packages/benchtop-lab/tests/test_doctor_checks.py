# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The pure `check_*` functions behind `benchtop doctor`: every check judged passing and failing.

Each problem must carry a fix (CLAUDE.md: errors say what happened and the next command to run), and a check's
`required` flag must not depend on the outcome, so `--json` consumers can rely on it.
"""

import pytest

from benchtop_core.compat import HubLogin, LeRobotVersion, TorchInfo
from benchtop_lab.doctor.checks import (
    GL_PACKAGES,
    SYNC,
    CheckResult,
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
    clip,
)

CPU_TORCH = TorchInfo(
    version="2.15.0+cpu", cuda_available=False, cuda_device=None, mps_available=False, device="cpu"
)


def assert_problem(result: CheckResult, status: Status) -> None:
    """A warning or failure names what was found and how to fix it."""
    assert result.status is status
    assert result.summary
    assert result.fix, f"{result.id}: a {status} needs a fix"


def assert_passed(result: CheckResult) -> None:
    assert result.status is Status.PASS
    assert result.fix is None


# --- Python


@pytest.mark.parametrize("version", [(3, 12, 0), (3, 12, 16), (3, 13, 1)])
def test_python_tested_versions_pass(version: tuple[int, int, int]) -> None:
    result = check_python(version)
    assert_passed(result)
    assert result.summary == ".".join(map(str, version))
    assert result.required


@pytest.mark.parametrize("version", [(3, 11, 9), (3, 10, 0), (2, 7, 18)])
def test_python_older_than_3_12_fails_with_install_command(version: tuple[int, int, int]) -> None:
    result = check_python(version)
    assert_problem(result, Status.FAIL)
    assert "3.12 or newer" in result.summary
    assert result.fix is not None
    assert result.fix.startswith("uv python install 3.12")


def test_python_newer_than_tested_warns_but_stays_required() -> None:
    result = check_python((3, 14, 0))
    assert_problem(result, Status.WARN)
    assert "untested" in result.summary
    assert result.required


# --- OS, CPU, memory


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
def test_linux_and_macos_pass(system: str) -> None:
    result = check_os(system, "6.1", "x86_64")
    assert_passed(result)
    assert result.summary == f"{system} 6.1 (x86_64)"
    assert not result.required


def test_windows_warns_and_points_to_wsl() -> None:
    result = check_os("Windows", "11", "AMD64")
    assert_problem(result, Status.WARN)
    assert result.fix is not None
    assert "wsl --install" in result.fix


def test_unknown_os_warns() -> None:
    result = check_os("FreeBSD", "14.0", "amd64")
    assert_problem(result, Status.WARN)
    assert "untested platform" in result.summary


@pytest.mark.parametrize(("count", "status"), [(4, Status.PASS), (64, Status.PASS), (2, Status.WARN)])
def test_cpu_count(count: int, status: Status) -> None:
    result = check_cpu(count)
    assert result.status is status
    assert str(count) in result.summary
    assert not result.required


def test_cpu_count_unknown_warns() -> None:
    assert_problem(check_cpu(None), Status.WARN)


@pytest.mark.parametrize(
    ("ram", "status"), [(7.6, Status.PASS), (7.0, Status.PASS), (31.3, Status.PASS), (6.9, Status.WARN)]
)
def test_an_8_gb_machine_has_enough_memory(ram: float, status: Status) -> None:
    """A machine sold as 8 GB reports about 7.6 GiB; it must not be told it has too little."""
    result = check_ram(ram)
    assert result.status is status
    assert f"{ram:.1f} GiB" in result.summary
    assert not result.required


# --- disk


@pytest.mark.parametrize(
    ("free", "status"), [(1.9, Status.FAIL), (2.0, Status.WARN), (9.9, Status.WARN), (10.0, Status.PASS)]
)
def test_disk_thresholds(free: float, status: Status) -> None:
    result = check_disk(free)
    assert result.status is status
    assert result.required
    if status is not Status.PASS:
        assert_problem(result, status)


def test_disk_summary_never_names_the_folder() -> None:
    """Learners paste doctor output into issues; paths often contain their user name."""
    assert "/" not in check_disk(50.0).summary
    assert "/" not in check_disk(1.0).summary


# --- MuJoCo and rendering


def test_mujoco_4_passes() -> None:
    result = check_mujoco("4.0.1")
    assert_passed(result)
    assert result.summary == "4.0.1"
    assert result.required


def test_mujoco_missing_fails_with_sync() -> None:
    result = check_mujoco(None, "No package metadata was found for mujoco")
    assert_problem(result, Status.FAIL)
    assert result.summary.startswith("not installed")
    assert result.fix == SYNC


def test_mujoco_installed_but_not_importable_fails_with_reinstall() -> None:
    result = check_mujoco("4.0.1", "ImportError: libmujoco.so.4: cannot open shared object file")
    assert_problem(result, Status.FAIL)
    assert "4.0.1 is installed but cannot be imported" in result.summary
    assert result.fix == f"{SYNC} --reinstall-package mujoco"


@pytest.mark.parametrize(
    "error",
    [
        "ArgumentError: argument 1: AttributeError: 'NoneType' object has no attribute 'glGetError'",
        "ImportError: Unable to load OpenGL library",
        "OSError: libEGL.so.1: cannot open shared object file",
    ],
)
def test_mujoco_failing_to_load_opengl_on_linux_points_to_the_gl_packages(error: str) -> None:
    # Regression (S63): minimal Ubuntu with MUJOCO_GL=egl lacked libOpenGL.so.0; reinstalling won't help.
    result = check_mujoco("4.0.1", error, "Linux")
    assert_problem(result, Status.FAIL)
    assert result.fix == GL_PACKAGES
    assert "libopengl0" in GL_PACKAGES
    assert check_mujoco("4.0.1", error, "Darwin").fix == f"{SYNC} --reinstall-package mujoco"


def test_mujoco_other_major_warns() -> None:
    result = check_mujoco("3.3.2")
    assert_problem(result, Status.WARN)
    assert "tested with 4.x" in result.summary


@pytest.mark.parametrize(
    ("backend", "label"), [("egl", "MUJOCO_GL=egl"), (None, "MUJOCO_GL unset (platform default)")]
)
def test_render_pass_names_the_backend(backend: str | None, label: str) -> None:
    result = check_render(backend, RenderOutcome(ok=True, detail="rendered"), None, "Linux")
    assert_passed(result)
    assert result.summary == f"{label}; 64\N{MULTIPLICATION SIGN}64 test scene rendered"
    assert result.required


def test_render_failure_suggests_the_backend_that_works() -> None:
    failed = RenderOutcome(ok=False, detail="RuntimeError: cannot initialize GLFW")
    result = check_render(None, failed, "egl", "Linux")
    assert_problem(result, Status.FAIL)
    assert "cannot initialize GLFW" in result.summary
    assert result.fix is not None
    assert result.fix.startswith("export MUJOCO_GL=egl")


@pytest.mark.parametrize(
    ("system", "expected"),
    [
        ("Linux", "sudo apt-get install -y libegl1"),
        ("Darwin", "unset MUJOCO_GL"),
        ("Windows", "WSL 2"),
    ],
)
def test_render_failure_without_fallback_gives_a_platform_fix(system: str, expected: str) -> None:
    failed = RenderOutcome(ok=False, detail="no image after 60 s")
    result = check_render("egl", failed, None, system)
    assert_problem(result, Status.FAIL)
    assert result.fix is not None
    assert expected in result.fix


# --- LeRobot


def test_lerobot_in_range_passes() -> None:
    result = check_lerobot(LeRobotVersion(installed="0.7.0", required=">=0.7,<0.8", supported=True))
    assert_passed(result)
    assert result.summary == "0.7.0 (supported: >=0.7,<0.8)"


def test_lerobot_missing_fails() -> None:
    result = check_lerobot(LeRobotVersion(installed=None, required=">=0.7,<0.8", supported=False))
    assert_problem(result, Status.FAIL)
    assert result.summary == "not installed"
    assert result.fix == SYNC


@pytest.mark.parametrize("installed", ["0.6.2", "0.8.0", "not-a-version"])
def test_lerobot_out_of_range_fails_and_names_the_range(installed: str) -> None:
    result = check_lerobot(LeRobotVersion(installed=installed, required=">=0.7,<0.8", supported=False))
    assert_problem(result, Status.FAIL)
    assert installed in result.summary
    assert ">=0.7,<0.8" in result.summary
    assert result.required


# --- ffmpeg


def test_ffmpeg_found_passes() -> None:
    assert_passed(check_ffmpeg("/usr/bin/ffmpeg", "Linux"))


@pytest.mark.parametrize(
    ("system", "command"), [("Linux", "sudo apt-get install -y ffmpeg"), ("Darwin", "brew install ffmpeg")]
)
def test_ffmpeg_missing_warns_and_is_optional(system: str, command: str) -> None:
    result = check_ffmpeg(None, system)
    assert_problem(result, Status.WARN)
    assert result.fix == command
    assert not result.required


def test_ffmpeg_summary_never_names_the_path() -> None:
    assert "/" not in check_ffmpeg("/home/someone/bin/ffmpeg", "Linux").summary


# --- PyTorch


def test_torch_cpu_passes_and_says_cpu_is_fine() -> None:
    result = check_torch(CPU_TORCH)
    assert_passed(result)
    assert result.summary.startswith("2.15.0+cpu; device: CPU")


def test_torch_reports_the_cuda_device() -> None:
    info = TorchInfo(
        version="2.15.0+cu132",
        cuda_available=True,
        cuda_device="NVIDIA T4",
        mps_available=False,
        device="cuda",
    )
    assert check_torch(info).summary == "2.15.0+cu132; device: CUDA (NVIDIA T4)"


def test_torch_reports_mps() -> None:
    info = TorchInfo(
        version="2.15.0", cuda_available=False, cuda_device=None, mps_available=True, device="mps"
    )
    assert check_torch(info).summary == "2.15.0; device: MPS (Apple GPU)"


def test_torch_missing_fails_with_reinstall() -> None:
    result = check_torch(None, "No module named 'torch'")
    assert_problem(result, Status.FAIL)
    assert "No module named 'torch'" in result.summary
    assert result.fix == f"{SYNC} --reinstall-package torch"
    assert result.required


# --- Hugging Face login


def test_hub_login_present_passes_without_showing_the_token() -> None:
    result = check_hub_login(HubLogin(logged_in=True))
    assert_passed(result)
    assert result.summary == "token found (not shown)"


@pytest.mark.parametrize("login", [HubLogin(logged_in=False), None])
def test_hub_login_absent_is_skipped_not_failed(login: HubLogin | None) -> None:
    result = check_hub_login(login)
    assert result.status is Status.SKIP
    assert not result.required
    assert result.fix is not None
    assert "hf auth login" in result.fix


# --- review follow-ups: imports, long errors, GL environment


def test_lerobot_that_cannot_be_imported_fails_with_reinstall() -> None:
    found = LeRobotVersion(installed="0.7.0", required=">=0.7,<0.8", supported=True)
    result = check_lerobot(found, "ImportError: libavformat.so.61: cannot open shared object file")
    assert_problem(result, Status.FAIL)
    assert result.summary.startswith("0.7.0 is installed but cannot be imported (ImportError: libavformat")
    assert result.fix == f"{SYNC} --reinstall-package lerobot"
    assert result.required


def test_long_errors_are_clipped_in_the_summary_and_kept_in_detail() -> None:
    error = "GLError: " + "x" * 300
    result = check_render("egl", RenderOutcome(ok=False, detail=error), None, "Linux")
    assert len(result.summary) < 160
    assert result.summary.endswith("\N{HORIZONTAL ELLIPSIS})")
    assert result.detail == error


def test_short_errors_have_no_separate_detail() -> None:
    result = check_render("egl", RenderOutcome(ok=False, detail="GLError: no context"), None, "Linux")
    assert result.detail is None
    assert "(GLError: no context)" in result.summary


@pytest.mark.parametrize(("text", "expected"), [("a  b\n c", "a b c"), ("x" * 100, "x" * 100)])
def test_clip_keeps_short_text_on_one_line(text: str, expected: str) -> None:
    assert clip(text) == expected


def test_clip_cuts_long_text_to_the_limit() -> None:
    assert clip("word " * 50, limit=20) == "word word word word\N{HORIZONTAL ELLIPSIS}"


def test_a_conflicting_pyopengl_platform_is_named_as_the_cause() -> None:
    detail = (
        "ImportError: Cannot use EGL rendering platform. The PYOPENGL_PLATFORM environment variable is set"
    )
    result = check_render("egl", RenderOutcome(ok=False, detail=detail), "osmesa", "Linux")
    assert result.fix is not None
    assert result.fix.startswith("unset PYOPENGL_PLATFORM")


def test_macos_failure_with_mujoco_gl_unset_does_not_say_unset_it() -> None:
    result = check_render(None, RenderOutcome(ok=False, detail="no image"), None, "Darwin")
    assert result.fix is not None
    assert "unset MUJOCO_GL" not in result.fix
    assert result.fix.startswith(SYNC)


def test_disk_that_cannot_be_measured_warns() -> None:
    result = check_disk(None)
    assert_problem(result, Status.WARN)
    assert result.required
