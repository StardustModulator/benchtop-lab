# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S30 cross-check, observation path: the grader feeds a checkpoint what `lerobot-eval` feeds it (slow).

`tests/test_grade_matches_lerobot_eval.py` compares outcomes with a checkpoint that ignores its inputs. This
test closes the other half: a randomly initialised ACT checkpoint that reads the joint state, the object
poses and a 16x16 front camera acts on one seeded episode twice, step by step:

- the grader's way: `LeRobotCheckpointAdapter` on the grader's own environment, through `run_episode`;
- LeRobot's way: `lerobot-eval`'s own `rollout` loop on the task's EnvHub export, with the policy, the
  pre/post-processors and the env processors built as `lerobot-eval` builds them.

Random weights make every action depend on every input, so a difference anywhere on the way (observation
keys, image layout or scaling, normalisation, the action chunk queue, units) shows up as a different action.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest
from benchtop_tiny_policies import save_tiny_act

from benchtop_grade.adapters import LeRobotCheckpointAdapter
from benchtop_grade.episode import build_env, resolved_config, run_episode
from benchtop_sim import BenchtopEnv, EnvConfig
from benchtop_sim.envhub import export
from benchtop_sim.splits import VAL_START
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy.typing as npt

pytestmark = pytest.mark.slow

TASK = "reach"
SEED = VAL_START + 3
IMAGE = 16
STEPS = 24
INPUTS = ("state", "environment_state", "front")


class _Recording:
    """Delegates to a grader adapter and keeps every action it returns."""

    def __init__(self, adapter: LeRobotCheckpointAdapter) -> None:
        self.adapter = adapter
        self.actions: list[npt.NDArray[np.float32]] = []

    def __getattr__(self, name: str) -> object:
        return getattr(self.adapter, name)

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        action = self.adapter.act(obs, info)
        self.actions.append(np.array(action, copy=True))
        return action


def _grader_actions(checkpoint: Path, *, region: str) -> npt.NDArray[np.float32]:
    base = EnvConfig(cameras=("front",), image_size=(IMAGE, IMAGE), episode_length=STEPS)
    config = resolved_config(base, region=region, task=TASK, environment_state=True)
    env = build_env(TASK, config, None)
    adapter = LeRobotCheckpointAdapter(
        checkpoint, policy_inputs=INPUTS, image_size=(IMAGE, IMAGE), ref="tiny"
    )
    recording = _Recording(adapter)
    try:
        adapter.bind(env)
        run_episode(env, recording, SEED, tuple(make_task(TASK).stages))  # type: ignore[arg-type]
    finally:
        adapter.close()
        env.close()
    return np.stack(recording.actions)


def _lerobot_actions(folder: Path, checkpoint: Path, *, region: str) -> npt.NDArray[np.float32]:
    """One episode through `lerobot.scripts.lerobot_eval.rollout`, set up as `lerobot-eval`'s `eval_main`."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import HubEnvConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import rollout

    options = {
        "cameras": ["front"],
        "image_size": [IMAGE, IMAGE],
        "environment_state": True,
        "region": region,
        "episode_length": STEPS,
    }
    env_cfg = HubEnvConfig(hub_path=str(folder), trust_remote_code=True, make_env_kwargs=options)
    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.pretrained_path = checkpoint
    policy_cfg.device = "cpu"
    with warnings.catch_warnings():
        # This process imported the installed benchtop_sim before LeRobot loads the export's copy.
        warnings.filterwarnings("ignore", message="Using the benchtop_sim .* already imported")
        envs = make_env(env_cfg, n_envs=1, use_async_envs=False, trust_remote_code=True)
    (vector,) = (env for tasks in envs.values() for env in tasks.values())
    try:
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
        policy.eval()
        pre, post = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "rename_observations_processor": {"rename_map": {}},
            },
        )
        with torch.no_grad():
            data = rollout(vector, policy, env_pre, env_post, pre, post, seeds=[SEED])
    finally:
        vector.close()
    actions: npt.NDArray[np.float32] = data["action"][0].numpy()
    done = data["done"][0].numpy()
    # Steps after the episode ended are padding; keep the steps up to and including the first done.
    return actions[: int(np.argmax(done)) + 1] if done.any() else actions


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    probe = BenchtopEnv(make_task(TASK), EnvConfig(cameras=(), environment_state=True))
    obs, _ = probe.reset(seed=SEED)
    width = int(np.asarray(obs["environment_state"]).shape[0])
    probe.close()
    return save_tiny_act(
        tmp_path_factory.mktemp("act") / "pretrained_model",
        environment_state=width,
        cameras={"front": (IMAGE, IMAGE)},
        seed=3,
    )


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return export(TASK, tmp_path_factory.mktemp("envhub") / TASK).path


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_the_grader_and_lerobot_eval_compute_the_same_actions(
    checkpoint: Path, folder: Path, region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUJOCO_GL", "egl")
    grader = _grader_actions(checkpoint, region=region)
    lerobot = _lerobot_actions(folder, checkpoint, region=region)
    assert grader.shape == lerobot.shape == (STEPS, 6)
    assert np.ptp(grader, axis=0).max() > 1e-3, "the random policy should not act the same on every step"
    np.testing.assert_allclose(grader, lerobot, rtol=0, atol=1e-3)
