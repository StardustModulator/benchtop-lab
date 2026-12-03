# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The instructor grader image (`docker/grader/Dockerfile`) keeps the isolation PLAN §7.6 promises.

Docker is not available in CI's test jobs, so these checks read the files: the image installs the locked
environment only, runs as an unprivileged user, never reaches the Hub, and the documented command mounts
submissions read-only with no network.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "docker" / "grader" / "Dockerfile").read_text()
GUIDE = (ROOT / "docs" / "guides" / "batch-grading.md").read_text()


def _instructions(name: str) -> list[str]:
    return [line for line in DOCKERFILE.splitlines() if line.startswith(f"{name} ")]


def test_installs_the_locked_environment_only() -> None:
    assert "uv sync --frozen --no-dev --all-packages --extra cpu" in DOCKERFILE
    assert not re.search(r"(curl|wget)\b", DOCKERFILE)
    assert all(":" in line.split()[1] for line in _instructions("FROM"))  # pinned base tags
    copy_from = [line for line in _instructions("COPY") if "--from=" in line]
    assert all(re.search(r":\d+\.\d+\.\d+ ", line) for line in copy_from)  # pinned uv version


def test_runs_unprivileged_offline_and_without_a_display() -> None:
    users = _instructions("USER")
    assert users
    assert users[-1] != "USER root"
    env = "\n".join(line for line in DOCKERFILE.splitlines() if "=" in line)
    for setting in ("HF_HUB_OFFLINE=1", "MUJOCO_GL=osmesa", "HOME=/tmp"):
        assert setting in env
    assert _instructions("ENTRYPOINT") == ['ENTRYPOINT ["benchtop", "grade"]']


def test_the_documented_command_isolates_each_run() -> None:
    for text in (DOCKERFILE, GUIDE):
        for flag in ("--network none", "--read-only", "--cap-drop ALL", ":/submissions:ro"):
            assert flag in text, flag


def test_the_build_context_leaves_out_secrets_and_environments() -> None:
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    for entry in (".git", ".venv", ".env", "outputs"):
        assert entry in ignored
