# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared test setup: a neutral terminal for CLI tests, and a faked healthy machine for `benchtop doctor`."""

import dataclasses
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import typer.rich_utils

from benchtop_core.compat import HubLogin, LeRobotVersion, TorchInfo
from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_lab.console import configure_help_output
from benchtop_lab.doctor.checks import RenderOutcome
from benchtop_lab.doctor.runner import Probes

COLOUR_VARIABLES = (
    "NO_COLOR",
    "FORCE_COLOR",
    "GITHUB_ACTIONS",
    "PY_COLORS",
    "TERM",
    "COLUMNS",
    "TERMINAL_WIDTH",
)


@pytest.fixture(autouse=True)
def neutral_terminal_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Remove colour variables (CI and some runners set them) and reset Typer's import-time globals."""
    for name in COLOUR_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    saved = (typer.rich_utils.FORCE_TERMINAL, typer.rich_utils.COLOR_SYSTEM)
    configure_help_output(os.environ)
    yield
    typer.rich_utils.FORCE_TERMINAL, typer.rich_utils.COLOR_SYSTEM = saved


FINGERPRINT = EnvironmentFingerprint(
    os="Linux",
    os_release="6.1",
    machine="x86_64",
    python="3.12.16",
    python_implementation="CPython",
    cpu="",
    cpu_count=8,
    ram_gb=16.0,
    torch_device="cpu",
    gpu=None,
    mujoco_gl=None,
    packages={"mujoco": "4.0.1"},
    git_commit=None,
)
SUPPORTED = LeRobotVersion(installed="0.7.0", required=">=0.7,<0.8", supported=True)
CPU_TORCH = TorchInfo(
    version="2.15.0+cpu", cuda_available=False, cuda_device=None, mps_available=False, device="cpu"
)
RENDERED = RenderOutcome(ok=True, detail="rendered")


def _healthy(**overrides: Any) -> Probes:
    """Probes for a healthy Linux machine, with `overrides` replacing individual probes."""
    probes = Probes(
        env={},
        cwd=Path("/work"),
        python_version=lambda: (3, 12, 16),
        system=lambda: "Linux",
        release=lambda: "6.1",
        machine=lambda: "x86_64",
        cpu_count=lambda: 8,
        ram_gib=lambda: 16.0,
        disk_free_gib=lambda _path: 100.0,
        mujoco_version=lambda: "4.0.1",
        render=lambda _backend, _fallback: RENDERED,
        lerobot=lambda: SUPPORTED,
        lerobot_import=lambda: None,
        which=lambda name: f"/usr/bin/{name}",
        torch=lambda: CPU_TORCH,
        hub_login=lambda: HubLogin(logged_in=True),
        fingerprint=lambda _cwd, _env: FINGERPRINT,
    )
    return dataclasses.replace(probes, **overrides)


ProbeFactory = Callable[..., Probes]


@pytest.fixture
def healthy() -> ProbeFactory:
    """`healthy(**overrides)` builds `Probes` for a healthy Linux machine with some probes replaced."""
    return _healthy
