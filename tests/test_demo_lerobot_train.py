# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S21 acceptance: a `benchtop demo` dataset loads in LeRobot and `lerobot-train` trains ACT on it (CPU).

The demo is recorded with both cameras through the real CLI, so the test covers rendering, AV1 video encoding,
the recording log and LeRobot's reader. Training runs the command the CLI prints (`train_command`), with a
small ACT, no pretrained backbone (that would download ImageNet weights) and 10 steps. Nothing touches the
network: the dataset is local and the Hub is offline.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchtop_core.compat import DatasetRecorder, open_dataset
from benchtop_lab.demo.commands import train_command
from benchtop_lab.demo.record import DemoResult

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.slow

STEPS = 10
SIDE = 64
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled"}
# Headless Linux renders through EGL (as CI's slow job does); elsewhere MuJoCo's default backend is used.
_GL = {"MUJOCO_GL": "egl"} if sys.platform == "linux" and not os.environ.get("MUJOCO_GL") else {}
_PROBE = (
    "import mujoco; from benchtop_sim.render import open_renderer; "
    "open_renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).close()"
)
SMALL_ACT = (
    "--policy.pretrained_backbone_weights=null",
    "--policy.dim_model=64",
    "--policy.dim_feedforward=128",
    "--policy.n_encoder_layers=1",
    "--policy.n_decoder_layers=1",
    "--policy.chunk_size=10",
    "--policy.n_action_steps=10",
)


@pytest.fixture(scope="module")
def rendering() -> None:
    """Camera images need an offscreen OpenGL context: required on Linux (CI has EGL), optional elsewhere."""
    probe = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, env={**os.environ, **_GL}, check=False
    )
    if probe.returncode == 0:
        return
    reason = (probe.stderr.strip().splitlines() or ["no output"])[-1]
    if sys.platform == "linux":
        pytest.fail(f"Offscreen rendering is unavailable on Linux (install EGL, set MUJOCO_GL=egl): {reason}")
    pytest.skip(f"No offscreen OpenGL context on this machine: {reason}")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory, rendering: None) -> Path:
    root = tmp_path_factory.mktemp("demo") / "reach-demo"
    argv = [sys.executable, "-m", "benchtop_lab", "demo", "reach", "--episodes", "2", "--out", str(root)]
    argv += ["--height", str(SIDE), "--width", str(SIDE)]
    proc = subprocess.run(
        argv, capture_output=True, text=True, env={**os.environ, **_GL, **OFFLINE}, check=False, timeout=600
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "Saved 2 episodes" in proc.stdout
    assert "Svt[" not in proc.stderr  # the encoder's chatter is hidden
    return root


def test_the_demo_dataset_loads_in_lerobot_with_both_cameras(dataset: Path) -> None:
    view = open_dataset(dataset)
    assert view.info.total_episodes == 2
    assert view.info.codebase_version.startswith("v3.")
    assert view.camera_keys == ("observation.images.front", "observation.images.wrist")
    for key in view.camera_keys:
        assert view.features[key].dtype == "video"
        assert view.features[key].shape == (SIDE, SIDE, 3)
    frame = view.frame(0, images=True)
    front = np.asarray(frame["observation.images.front"])
    assert front.shape == (SIDE, SIDE, 3)
    assert front.dtype == np.uint8
    assert front.std() > 5  # a rendered scene, not a blank frame
    assert [str(t) for t in view.tasks]
    log = DatasetRecorder.read_log(dataset)
    assert [ep["seed"] for ep in log.episodes] == [0, 1]
    assert sum(int(str(ep["frames"])) for ep in log.episodes) == view.info.total_frames


def test_lerobot_train_runs_act_for_ten_steps_on_the_cpu(dataset: Path, tmp_path: Path) -> None:
    printed = shlex.split(train_command(DemoResult(root=dataset, repo_id="local/reach-demo")))
    assert printed[0] == "lerobot-train"
    flags = [flag for flag in printed[1:] if not flag.startswith("--output_dir=")]
    argv = [sys.executable, "-m", "lerobot.scripts.lerobot_train", *flags, *SMALL_ACT]
    argv += [
        f"--steps={STEPS}",
        "--batch_size=4",
        "--num_workers=0",
        "--log_freq=5",
        "--save_checkpoint=false",
    ]
    argv += [
        "--env_eval_freq=0",
        "--eval_steps=0",
        "--trackio.enable=false",
        f"--output_dir={tmp_path / 'train'}",
    ]
    proc = subprocess.run(
        argv, capture_output=True, text=True, env={**os.environ, **OFFLINE}, check=False, timeout=1200
    )
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, log[-4000:]
    assert re.search(rf"\bstep:{STEPS}\b", log), log[-2000:]
    assert "dataset.num_episodes=2" in log
    losses = [float(m) for m in re.findall(r"\bloss:([0-9.]+)", log)]
    assert losses
    assert all(np.isfinite(losses))
