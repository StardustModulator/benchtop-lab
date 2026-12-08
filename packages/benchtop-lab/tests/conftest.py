# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared test setup: a neutral terminal for CLI tests, a faked healthy machine for `benchtop doctor`, and
P3's scaling experiment with its commands faked (`Chapter7`)."""

import dataclasses
import json
import os
import shutil
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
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


P3_PROJECT = Path(__file__).resolve().parents[3] / "projects" / "p3_first_policy"
P3_GRADE_TEMPLATE = P3_PROJECT / "reference" / "scaling" / "grade-25" / "results.json"
"""A real practice grade (the reference run's 25 demonstrations, 3 of 30), the template of the fake grades."""


def _option(argv: tuple[str, ...], name: str) -> str:
    for index, arg in enumerate(argv):
        if arg == name:
            return argv[index + 1]
        if arg.startswith(name + "="):
            return arg.partition("=")[2]
    raise AssertionError(f"{name} missing from {argv}")


class Chapter7:
    """A fake `Runner` for the scaling experiment: each command leaves the files the real one would.

    `benchtop demo` writes `meta/info.json`, `lerobot-train` a checkpoint (weights, `train_config.json` and
    the `last` link), and `benchtop grade` a `results.json` from `P3_GRADE_TEMPLATE` naming that checkpoint,
    with the ref resolved and the weights' SHA-256, as the grader records them. `fail` makes one tool exit 2;
    `before` runs a callback before each command (to edit files mid-run).
    """

    FRAMES_PER_EPISODE = 260

    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.fail: str | None = None
        self.before: Callable[[Any], None] | None = None

    def tools(self) -> list[str]:
        return [Path(call.argv[0]).name + (" " + call.argv[1] if call.argv[1] in {"demo", "grade"} else "")
                for call in self.calls]  # fmt: skip

    def __call__(self, command: Any, project: Path) -> int:
        self.calls.append(command)
        if self.before is not None:
            self.before(command)
        tool = Path(command.argv[0]).name
        if self.fail is not None and self.fail in {tool, command.argv[1]}:
            return 2
        if command.argv[1] == "demo":
            self.demo(project, command.argv)
        elif tool == "lerobot-train":
            self.train(project, command.argv)
        elif command.argv[1] == "grade":
            self.grade(project, command.argv)
        return 0

    def demo(self, project: Path, argv: tuple[str, ...]) -> None:
        episodes = int(_option(argv, "--episodes"))
        meta = project / _option(argv, "--out") / "meta"
        meta.mkdir(parents=True)
        info = {"total_episodes": episodes, "total_frames": episodes * self.FRAMES_PER_EPISODE}
        (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")

    def train(self, project: Path, argv: tuple[str, ...]) -> None:
        steps = int(_option(argv, "--steps"))
        checkpoints = project / _option(argv, "--output_dir") / "checkpoints"
        model = checkpoints / f"{steps:06d}" / "pretrained_model"
        model.mkdir(parents=True)
        (model / "model.safetensors").write_bytes(f"weights of {argv}".encode())
        config = {
            "policy": {"type": _option(argv, "--policy.type")},
            "dataset": {"root": _option(argv, "--dataset.root")},
            "steps": steps,
            "batch_size": int(_option(argv, "--batch_size")),
        }
        (model / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
        (checkpoints / "last").symlink_to(f"{steps:06d}")

    def grade(self, project: Path, argv: tuple[str, ...]) -> None:
        from benchtop_grade.documents import file_sha256, load_results

        checkpoint = project / _option(argv, "--policy").partition("=")[2]
        template = load_results(P3_GRADE_TEMPLATE)
        policy = template.policies[0].model_copy(
            update={
                "ref": checkpoint.resolve().relative_to(project.resolve()).as_posix(),
                "checkpoint_sha256": file_sha256(checkpoint / "model.safetensors"),
            }
        )
        results = template.model_copy(update={"policies": [policy], "created_at_utc": datetime.now(UTC)})
        out = project / _option(argv, "--out")
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(results.model_dump_json(indent=2), encoding="utf-8")


@pytest.fixture
def chapter7() -> Chapter7:
    """A fresh fake runner of chapter 7's commands."""
    return Chapter7()


@pytest.fixture
def p3_project(tmp_path: Path) -> Path:
    """A P3 project folder: the rubric and the reference solution's reflections (predicting 25, 50, 100)."""
    project = tmp_path / "p3_first_policy"
    project.mkdir()
    shutil.copy(P3_PROJECT / "rubric.yaml", project / "rubric.yaml")
    shutil.copy(P3_PROJECT / "solution" / "reflections.md", project / "reflections.md")
    return project
