# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The exported `env.py`: LeRobot's EnvHub contract, option checking, and running without Benchtop installed.

The module is loaded the way LeRobot loads it (`importlib.util.spec_from_file_location`, never added to
`sys.modules`). LeRobot itself drives it in the slow contract tests (`tests/test_lerobot_envhub_contract.py`).
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import pytest

import benchtop_sim
from benchtop_sim.envhub import MANIFEST_NAME, export

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

_COUNTER = itertools.count()


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return export("reach", tmp_path_factory.mktemp("envhub") / "reach").path


def load(folder: Path) -> ModuleType:
    """Import `folder/env.py` as LeRobot's EnvHub loader does."""
    spec = importlib.util.spec_from_file_location(f"hub_env_test_{next(_COUNTER)}", folder / "env.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def hub(folder: Path) -> ModuleType:
    # This process imported the installed benchtop_sim first, so the folder says it uses that one.
    with pytest.warns(UserWarning, match="already imported"):
        return load(folder)


def test_module_declares_the_task_and_lerobot_sim_conventions(hub: ModuleType) -> None:
    assert hub.TASK == "reach"
    assert {
        "fps": 30,
        "control_mode": "position",
        "semantics": "so101-joint-degrees-v1",
        "state_names": list(benchtop_sim.JOINT_NAMES),
        "action_names": list(benchtop_sim.JOINT_NAMES),
        "robot_type": "so_follower",
    } == hub.LEROBOT_SIM
    assert all(type(value) is not tuple for value in hub.LEROBOT_SIM.values())


def test_manifest_name_matches_the_exporter(hub: ModuleType) -> None:
    assert hub.MANIFEST_NAME == MANIFEST_NAME


def test_make_env_returns_one_suite_of_unwrapped_vector_envs(hub: ModuleType) -> None:
    envs = hub.make_env(n_envs=2, cameras=[], episode_length=3)
    assert list(envs) == ["reach"]
    assert list(envs["reach"]) == [0]
    vector = envs["reach"][0]
    try:
        assert type(vector) is gym.vector.SyncVectorEnv
        assert len(vector.env_fns) == 2
        obs, info = vector.reset(seed=[0, 1])
        assert obs["agent_pos"].shape == (2, 6)
        assert "pixels" not in obs
        assert list(info["is_success"]) == [False, False]
        assert vector.call("task") == ("reach", "reach")
        assert vector.get_attr("_max_episode_steps") == (3, 3)
        action = np.zeros((2, 6), np.float32)
        for _ in range(3):
            _, _, terminated, truncated, info = vector.step(action)
        assert not terminated.any()
        assert truncated.all()
    finally:
        vector.close()


def test_each_factory_builds_a_fresh_rgb_array_env(hub: ModuleType) -> None:
    vector = hub.make_env(n_envs=1, image_size=[24, 32], cameras=["front"])["reach"][0]
    vector.close()
    env = vector.env_fns[0]()
    other = vector.env_fns[0]()
    try:
        assert env is not other
        assert env.render_mode == "rgb_array"
        assert env.config.image_size == (24, 32)
        assert env.observation_space["pixels"]["front"].shape == (24, 32, 3)
    finally:
        env.close()
        other.close()


def test_async_envs_are_requested_with_use_async_envs(hub: ModuleType) -> None:
    vector = hub.make_env(n_envs=1, use_async_envs=True, cameras=[], episode_length=2)["reach"][0]
    try:
        assert type(vector) is gym.vector.AsyncVectorEnv
        obs, _ = vector.reset(seed=[3])
        assert obs["agent_pos"].shape == (1, 6)
    finally:
        vector.close()


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"fps": 15}, TypeError, r"unknown option\(s\) \['fps'\].*accepted options are \['cameras'"),
        ({"camera": ["front"]}, TypeError, r"unknown option\(s\) \['camera'\]"),
        ({"image_size": [0, 10]}, ValueError, "image_size"),
        ({"region": "moon"}, ValueError, "region"),
        ({"cameras": ["top"]}, ValueError, r"unknown camera\(s\) \['top'\].*scene has \['front', 'wrist'"),
        ({"cfg": object()}, TypeError, "takes no `cfg`"),
    ],
)
def test_bad_options_fail_before_any_env_is_built(
    hub: ModuleType, options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        hub.make_env(n_envs=1, **options)


@pytest.mark.parametrize("n_envs", [0, -1, True, 1.0, "2"])
def test_n_envs_must_be_a_positive_integer(hub: ModuleType, n_envs: object) -> None:
    with pytest.raises(ValueError, match="n_envs"):
        hub.make_env(n_envs=n_envs)


def test_env_py_alone_explains_that_the_manifest_is_missing(tmp_path: Path, folder: Path) -> None:
    shutil.copyfile(folder / "env.py", tmp_path / "env.py")
    with pytest.raises(FileNotFoundError, match=r"benchtop_export\.json is missing.*Export the folder again"):
        load(tmp_path)


def test_a_different_benchtop_sim_already_imported_is_refused(tmp_path: Path, folder: Path) -> None:
    copy = tmp_path / "reach"
    shutil.copytree(folder, copy)
    manifest = json.loads((copy / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["benchtop_sim_version"] = "0.0.1"
    (copy / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ImportError, match=r"exported with benchtop_sim 0\.0\.1.*fresh process"):
        load(copy)


def edited_copy(tmp_path: Path, folder: Path, edit: Any) -> Path:
    copy = tmp_path / "reach"
    shutil.copytree(folder, copy)
    manifest = json.loads((copy / MANIFEST_NAME).read_text(encoding="utf-8"))
    edit(manifest)
    (copy / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return copy


def test_same_version_with_different_code_is_refused(tmp_path: Path, folder: Path) -> None:
    def edit(manifest: dict[str, Any]) -> None:
        manifest["files"]["_vendor/benchtop_sim/env.py"] = "0" * 64

    with pytest.raises(ImportError, match=r"code differs from the copy in this EnvHub folder \(env\.py\)"):
        load(edited_copy(tmp_path, folder, edit))


@pytest.mark.parametrize("key", ["task", "benchtop_sim_version", "files"])
def test_an_incomplete_manifest_says_to_export_again(tmp_path: Path, folder: Path, key: str) -> None:
    with pytest.raises(ValueError, match=rf"lacks \['{key}'\].*overwrite=True"):
        load(edited_copy(tmp_path, folder, lambda manifest: manifest.pop(key)))


def test_the_vendored_folder_does_not_stay_on_sys_path(hub: ModuleType, folder: Path) -> None:
    vector = hub.make_env(n_envs=1, cameras=[], episode_length=2)["reach"][0]
    vector.close()
    assert str(folder / "_vendor") not in sys.path


# A fresh interpreter in which the installed benchtop_sim cannot be imported: only the export's copy can.
ISOLATED = textwrap.dedent(
    """
    import importlib.util, json, os, sys, warnings
    sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p or ".", "benchtop_sim"))]
    assert importlib.util.find_spec("benchtop_sim") is None, "benchtop_sim is still importable"
    warnings.simplefilter("error")
    folder = sys.argv[1]
    spec = importlib.util.spec_from_file_location("hub_env_isolated", os.path.join(folder, "env.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import benchtop_sim
    vector = module.make_env(n_envs=1, cameras=[], episode_length=2)["reach"][0]
    obs, info = vector.reset(seed=[7])
    obs, reward, terminated, truncated, info = vector.step(obs["agent_pos"])
    vector.close()
    print(json.dumps({
        "benchtop_sim": os.path.realpath(benchtop_sim.__file__),
        "lerobot_loaded": "lerobot" in sys.modules,
        "other_modules": sorted(
            name for name in sys.modules
            if name.split(".")[0] == "torch" or (name.startswith("benchtop_") and name != "benchtop_sim"
                                                and not name.startswith("benchtop_sim."))
        ),
        "vendor_on_path": os.path.join(folder, "_vendor") in sys.path,
        "reward": float(reward[0]),
        "shape": list(obs["agent_pos"].shape),
    }))
    """
)


def test_export_runs_without_benchtop_sim_installed(folder: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", ISOLATED, str(folder)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    vendored = (folder / "_vendor" / "benchtop_sim" / "__init__.py").resolve()
    assert report["benchtop_sim"] == str(vendored)
    assert report["shape"] == [1, 6]
    assert report["lerobot_loaded"] is False
    assert report["other_modules"] == []
    assert report["vendor_on_path"] is False
