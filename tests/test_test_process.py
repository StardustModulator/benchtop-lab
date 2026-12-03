# SPDX-License-Identifier: Apache-2.0
"""`run_command`, the subprocess helper of the LeRobot command-line tests, never waits on a grandchild.

Regression test for CI run 47085132574, where the slow job hung for 20 minutes after a `lerobot-record`
grandchild kept the pipes of `subprocess.run(capture_output=True)` open.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from benchtop_test_process import run_command

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="process groups are POSIX; `_gone` reads /proc"
)


def _gone(pid: int, within: float = 5.0) -> bool:
    """Whether `pid` no longer exists (or is a zombie waiting for init) within `within` seconds."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            state = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(") ", 1)[-1]
        except (FileNotFoundError, ProcessLookupError):  # reaped between the two checks
            return True
        if state.startswith("Z"):
            return True
        time.sleep(0.05)
    return False


def test_returns_the_exit_code_and_both_streams(tmp_path: Path) -> None:
    result = run_command(
        ["sh", "-c", "echo out; echo err >&2; exit 3"], cwd=tmp_path, env=os.environ, timeout=30
    )
    assert (result.returncode, result.stdout, result.stderr) == (3, "out\n", "err\n")


def test_a_timeout_returns_promptly_with_the_output_even_when_a_grandchild_holds_the_streams(
    tmp_path: Path,
) -> None:
    script = "sleep 60 & echo $! > grandchild.pid; echo started; wait"
    began = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_command(["sh", "-c", script], cwd=tmp_path, env=os.environ, timeout=3)
    assert time.monotonic() - began < 10
    assert raised.value.output == "started\n"
    assert _gone(int((tmp_path / "grandchild.pid").read_text()))


def test_a_grandchild_left_running_after_the_command_exits_is_killed(tmp_path: Path) -> None:
    result = run_command(["sh", "-c", "sleep 60 & echo $!"], cwd=tmp_path, env=os.environ, timeout=30)
    assert result.returncode == 0
    assert _gone(int(result.stdout))
