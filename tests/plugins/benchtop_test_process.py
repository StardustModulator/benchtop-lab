# SPDX-License-Identifier: Apache-2.0
"""Run a command line in tests without hanging on its children.

`subprocess.run(..., capture_output=True, timeout=...)` can block long past its timeout: when the timeout
fires it kills the child, then reads the pipes to the end, and a grandchild that inherited them (a LeRobot
command's worker or encoder process) keeps them open. CI's slow job once hung for 20 minutes that way on a
`lerobot-record` grandchild. `run_command` writes output to files instead of pipes, starts the command in its
own process group and kills the whole group on timeout and after it exits, so nothing outlives the test.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import tempfile
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def run_command(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run `argv` to completion and return its exit code and output, like `subprocess.run`.

    Args:
        argv: The command and its arguments.
        cwd: Working directory (default: the current one).
        env: The complete environment.
        timeout: Seconds before the command and every process it started are killed.

    Returns:
        The completed process with `stdout` and `stderr` as text.

    Raises:
        subprocess.TimeoutExpired: The command ran past `timeout`; carries the output so far.
    """
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out,
        tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err,
    ):
        process = subprocess.Popen(
            list(argv), stdout=out, stderr=err, cwd=cwd, env=dict(env), text=True, start_new_session=True
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_group(process)
            raise subprocess.TimeoutExpired(
                list(argv), timeout, output=_read(out), stderr=_read(err)
            ) from None
        except BaseException:
            # Ctrl-C included: the command runs in its own session, so the terminal's SIGINT never reaches it.
            kill_group(process)
            raise
        kill_group(process)
        return subprocess.CompletedProcess(list(argv), code, _read(out), _read(err))


def kill_group(process: subprocess.Popen[str]) -> None:
    """Kill every process left in `process`'s group, then reap it.

    `process` must have been started with `start_new_session=True`, so its group holds it and its children.
    A descendant that starts a session of its own escapes the kill. POSIX only: Windows has no `os.killpg`.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _read(file: IO[str]) -> str:
    file.seek(0)
    return file.read()
