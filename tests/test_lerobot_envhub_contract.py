# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S08 contract: LeRobot 0.7 drives every exported Benchtop task as an EnvHub env and as a sim robot.

Each test uses LeRobot's real entry points on a real `benchtop_sim.envhub.export_all`, once per task (S16):

- `compat.make_hub_env` (LeRobot's `make_env`, worker processes): the features LeRobot sees;
- the `lerobot-eval` command with an untrained policy checkpoint: a 2-episode evaluation and its success rate;
- the `lerobot-record --robot.type=sim` command with a scripted keyboard-equivalent teleoperator
  (`tests/plugins/benchtop_scripted_keys`): a 2-episode LeRobotDataset recorded with `robot_type=so_follower`.

The commands are the ones `docs/guides/lerobot-commands.md` documents. Images are 32x32 and episodes a few
steps long, so each task takes about half a minute on a CPU (rendering is the slow part, ADR-015).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from benchtop_scripted_keys import HOME, ScriptedKeysConfig, expected_actions

from benchtop_core.compat import make_hub_env, open_dataset
from benchtop_sim import JOINT_NAMES, TASKS
from benchtop_sim.envhub import export_all
from benchtop_sim.so101 import HOME as SIM_HOME

pytestmark = pytest.mark.slow

IMAGE = 32
OPTIONS: dict[str, Any] = {"image_size": [IMAGE, IMAGE], "episode_length": 8}
PLUGINS = Path(__file__).parent / "plugins"
BIN = Path(sys.executable).parent
CAMERAS = ("front", "wrist")
# Headless Linux renders through EGL (as CI's slow job does); elsewhere MuJoCo's default backend is used.
_GL = {"MUJOCO_GL": "egl"} if sys.platform == "linux" and not os.environ.get("MUJOCO_GL") else {}


_PROBE = (
    "import mujoco; from benchtop_sim.render import open_renderer; "
    "open_renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).close()"
)


@pytest.fixture(scope="module")
def rendering() -> None:
    """Camera images need an offscreen OpenGL context, probed once in a fresh process.

    Linux CI installs EGL, so a failure there is a real failure. GitHub's macOS runners are virtual machines
    on which MuJoCo's CGL backend finds no pixel format, so off Linux the camera tests skip instead.
    """
    probe = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        env={**os.environ, **_GL},
        check=False,
        timeout=120,
    )
    if probe.returncode == 0:
        return
    reason = (probe.stderr.strip().splitlines() or ["no output"])[-1]
    if sys.platform == "linux":
        pytest.fail(f"Offscreen rendering is unavailable on Linux (install EGL, set MUJOCO_GL=egl): {reason}")
    pytest.skip(f"No offscreen OpenGL context on this machine, so LeRobot cannot render cameras: {reason}")


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Every task, exported once for the whole module."""
    return {result.task: result.path for result in export_all(tmp_path_factory.mktemp("envhub"))}


@pytest.fixture(scope="module")
def folder(folders: dict[str, Path]) -> Path:
    return folders["reach"]


def run_cli(command: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run an installed LeRobot command headless, offline and without touching the user's caches."""
    env = {
        **os.environ,
        **_GL,
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(cwd / "hf-home"),
        "HF_LEROBOT_HOME": str(cwd / "lerobot-home"),
        "PYTHONPATH": os.pathsep.join(filter(None, [str(PLUGINS), os.environ.get("PYTHONPATH")])),
    }
    result = subprocess.run(
        [str(BIN / command), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, f"{command} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    # env.py warns when it falls back to an installed benchtop_sim; the run must use the export's own copy.
    assert "already imported" not in result.stderr, result.stderr[-3000:]
    return result


# ------------------------------------------------------------------------------ LeRobot's env factory


@pytest.mark.usefixtures("rendering")
@pytest.mark.parametrize("task", list(TASKS))
def test_lerobot_sees_both_cameras_and_the_joint_state(
    folders: dict[str, Path], task: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in _GL.items():  # the env worker processes inherit it
        monkeypatch.setenv(name, value)
    with warnings.catch_warnings():
        # This test process imported the installed benchtop_sim before LeRobot loads the folder.
        warnings.filterwarnings("ignore", message="Using the benchtop_sim .* already imported")
        envs = make_hub_env(folders[task], n_envs=2, use_async_envs=True, trust_remote_code=True, **OPTIONS)
    assert list(envs) == [task]
    vector = envs[task][0]
    try:
        descriptor = vector.descriptor
        features = {feature.name: feature for feature in descriptor.features}
        assert set(features) == {"observation.images.front", "observation.images.wrist", "observation.state"}
        for camera in CAMERAS:
            image = features[f"observation.images.{camera}"]
            assert (image.kind, image.dtype, image.shape) == ("rgb", "uint8", (IMAGE, IMAGE, 3))
        state = features["observation.state"]
        assert (state.dtype, state.shape, state.names) == ("float32", (6,), JOINT_NAMES)
        assert descriptor.action_feature.names == JOINT_NAMES
        assert (descriptor.robot_type, descriptor.fps, descriptor.control_mode) == (
            "so_follower",
            30,
            "position",
        )
        assert descriptor.semantics == "so101-joint-degrees-v1"
        assert descriptor.max_episode_steps == OPTIONS["episode_length"]

        obs, info = vector.reset(seed=[0, 1])
        for camera in CAMERAS:
            frames = obs[f"observation.images.{camera}"]
            assert (frames.shape, frames.dtype) == ((2, IMAGE, IMAGE, 3), np.uint8)
            assert frames.std() > 0, f"the {camera} camera renders a blank image"
        assert obs["observation.state"].shape == (2, 6)
        assert list(info["is_success"]) == [False, False]
        assert all(isinstance(text, str) and text for text in info["task"])

        action = obs["observation.state"].astype(np.float32)
        for _ in range(OPTIONS["episode_length"]):
            _, _, terminated, truncated, info = vector.step(action)
            assert info["is_success"].dtype == bool
        assert not terminated.any()
        assert truncated.all()
    finally:
        vector.close()


# ------------------------------------------------------------------------------ lerobot-eval


@pytest.fixture(scope="module")
def untrained_policy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny untrained ACT checkpoint for the env's features: a trivial policy for `lerobot-eval`."""
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,))}
    for camera in CAMERAS:
        inputs[f"observation.images.{camera}"] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, IMAGE, IMAGE)
        )
    config = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        device="cpu",
        push_to_hub=False,
        pretrained_backbone_weights=None,  # no ImageNet download
        use_vae=False,
        dim_model=32,
        n_heads=2,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        chunk_size=4,
        n_action_steps=4,
    )
    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("policy")
    ACTPolicy(config).save_pretrained(out)
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=None)
    preprocessor.save_pretrained(out)
    postprocessor.save_pretrained(out)
    return out


@pytest.mark.usefixtures("rendering")
@pytest.mark.parametrize("task", list(TASKS))
def test_lerobot_eval_runs_two_episodes_and_reports_a_success_rate(
    folders: dict[str, Path], task: str, untrained_policy: Path, tmp_path: Path
) -> None:
    output = tmp_path / "eval"
    run_cli(
        "lerobot-eval",
        f"--policy.path={untrained_policy}",
        "--policy.device=cpu",
        "--env.type=envhub",
        f"--env.hub_path={folders[task]}",
        "--env.trust_remote_code=true",
        f"--env.make_env_kwargs={json.dumps(OPTIONS)}",
        "--eval.n_episodes=2",
        "--eval.batch_size=1",
        "--seed=1000",
        f"--output_dir={output}",
        cwd=tmp_path,
    )
    info = json.loads((output / "eval_info.json").read_text(encoding="utf-8"))
    overall = info["overall"]
    assert overall["n_episodes"] == 2
    assert 0.0 <= overall["pc_success"] <= 100.0
    low, high = overall["pc_success_ci95"]
    assert low - 1e-9 <= overall["pc_success"] <= high + 1e-9
    assert list(info["per_group"]) == [task]
    assert [entry["task_group"] for entry in info["per_task"]] == [task]
    descriptions = json.loads((output / "task_descriptions.json").read_text(encoding="utf-8"))
    assert list(descriptions) == [f"{task}_0"]
    assert descriptions[f"{task}_0"], "LeRobot recorded no instruction for the task"
    assert sorted(path.name for path in (output / "videos" / f"{task}_0").iterdir()) == [
        "eval_episode_0.mp4",
        "eval_episode_1.mp4",
    ]


def test_lerobot_eval_refuses_an_export_without_trust_remote_code(
    folder: Path, untrained_policy: Path, tmp_path: Path
) -> None:
    sentinel = tmp_path / "ran"
    result = subprocess.run(
        [
            str(BIN / "lerobot-eval"),
            f"--policy.path={untrained_policy}",
            "--policy.device=cpu",
            "--env.type=envhub",
            f"--env.hub_path={folder}",
            "--eval.n_episodes=1",
            f"--output_dir={sentinel}",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, **_GL, "HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "hf-home")},
        cwd=tmp_path,
        check=False,
        timeout=600,
    )
    assert result.returncode != 0
    assert "Refusing to execute" in result.stdout + result.stderr
    assert not (sentinel / "eval_info.json").exists()


# ------------------------------------------------------------------------------ lerobot-record, sim robot


def test_scripted_keys_start_from_the_simulator_home_pose() -> None:
    assert SIM_HOME == HOME
    with pytest.raises(ValueError, match="keys must be"):
        ScriptedKeysConfig(keys="qz")
    assert expected_actions("q.a", 2.0, 3) == [
        (2.0, *HOME[1:]),
        (2.0, *HOME[1:]),
        HOME,
    ]


@pytest.mark.usefixtures("rendering")
@pytest.mark.parametrize("name", list(TASKS))
def test_sim_robot_records_a_two_episode_so_follower_dataset(
    folders: dict[str, Path], name: str, tmp_path: Path
) -> None:
    root = tmp_path / "dataset"
    keys, step, task = "qqwwee..rrttyyhh", 1.5, f"Benchtop {name}, scripted keys."
    run_cli(
        "lerobot-record",
        "--robot.type=sim",
        "--robot.env.type=envhub",
        f"--robot.env.hub_path={folders[name]}",
        "--robot.env.trust_remote_code=true",
        f"--robot.env.make_env_kwargs={json.dumps(OPTIONS)}",
        "--teleop.type=benchtop_scripted_keys",
        "--teleop.discover_packages_path=benchtop_scripted_keys",
        f"--teleop.keys={keys}",
        f"--teleop.step={step}",
        f"--dataset.repo_id=local/{name}-sim",
        f"--dataset.root={root}",
        f"--dataset.single_task={task}",
        "--dataset.fps=30",
        "--dataset.num_episodes=2",
        "--dataset.episode_time_s=60",
        "--dataset.reset_time_s=0",
        "--dataset.push_to_hub=false",
        "--dataset.no_stamp=true",
        "--play_sounds=false",
        cwd=tmp_path,
    )
    dataset = open_dataset(root)
    assert dataset.info.robot_type == "so_follower"
    assert dataset.info.fps == 30
    assert dataset.info.total_episodes == 2
    length = OPTIONS["episode_length"]
    assert [(episode.length, episode.tasks) for episode in dataset.episodes] == [(length, (task,))] * 2
    assert dataset.camera_keys == ("observation.images.front", "observation.images.wrist")
    for camera in dataset.camera_keys:
        assert dataset.features[camera].shape == (IMAGE, IMAGE, 3)
    for key in ("observation.state", "action"):
        assert dataset.features[key].names == JOINT_NAMES

    frames = [dataset.frame(index) for index in range(len(dataset))]
    sent = np.array([frame["action"] for frame in frames])
    np.testing.assert_allclose(sent, expected_actions(keys, step, 2 * length))
    states = np.array([frame["observation.state"] for frame in frames])
    assert states.shape == (2 * length, 6)
    assert {frame["task"] for frame in frames} == {task}
    # The arm follows the keys: the shoulder pan moves toward its raised target within the first episode.
    assert states[length - 1, 0] > states[0, 0]
    images = dataset.frame(0, images=True)
    for camera in dataset.camera_keys:
        image = images[camera]
        assert isinstance(image, np.ndarray)
        assert image.shape == (IMAGE, IMAGE, 3)
        assert image.dtype == np.uint8
