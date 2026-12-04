# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `benchtop_mlp` LeRobot plugin (S37, ADR-007): registration, validation, learning, chunking, loading.

Every test imports torch and LeRobot (several seconds), so the module is `slow`. The end-to-end run through
the real `lerobot-train` CLI is in `tests/test_train_baselines.py`.
"""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.slow

JOINTS = 6
ENV = 14


def _config(**overrides: Any) -> Any:
    from lerobot.configs.types import FeatureType, PolicyFeature

    from benchtop_core.policies.mlp import BenchtopMlpConfig

    features = {
        "input_features": {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(JOINTS,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(ENV,)),
        },
        "output_features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(JOINTS,))},
    }
    return BenchtopMlpConfig(**{**features, "device": "cpu", "push_to_hub": False, **overrides})


def _policy(**overrides: Any) -> Any:
    import torch

    from benchtop_core.policies.mlp.modeling_mlp import BenchtopMlpPolicy

    torch.manual_seed(0)
    return BenchtopMlpPolicy(_config(**overrides))


def _batch(n: int, chunk: int = 1, seed: int = 0) -> dict[str, Any]:
    import torch

    generator = torch.Generator().manual_seed(seed)
    state = torch.randn(n, JOINTS, generator=generator)
    env = torch.randn(n, ENV, generator=generator)
    # A target the MLP can learn exactly: a fixed linear map of the inputs, repeated over the chunk.
    weights = torch.linspace(-1, 1, (JOINTS + ENV) * JOINTS).reshape(JOINTS + ENV, JOINTS)
    action = (torch.cat([state, env], dim=-1) @ weights).unsqueeze(1).repeat(1, chunk, 1)
    return {
        "observation.state": state,
        "observation.environment_state": env,
        "action": action,
        "action_is_pad": torch.zeros(n, chunk, dtype=torch.bool),
    }


def test_lerobot_finds_the_config_model_and_processors_by_name() -> None:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors

    from benchtop_core.policies.mlp import POLICY_TYPE, BenchtopMlpConfig
    from benchtop_core.policies.mlp.modeling_mlp import BenchtopMlpPolicy

    assert POLICY_TYPE == "benchtop_mlp"
    assert PreTrainedConfig.get_choice_class(POLICY_TYPE) is BenchtopMlpConfig
    assert get_policy_class(POLICY_TYPE) is BenchtopMlpPolicy
    assert isinstance(make_policy_config(POLICY_TYPE, device="cpu"), BenchtopMlpConfig)
    preprocessor, postprocessor = make_pre_post_processors(_config())
    assert preprocessor is not None
    assert postprocessor is not None


def test_defaults_are_plain_single_step_behavior_cloning() -> None:
    from lerobot.optim import AdamWConfig

    config = _config()
    assert (config.n_obs_steps, config.chunk_size, config.n_action_steps) == (1, 1, 1)
    assert config.observation_delta_indices is None
    assert config.reward_delta_indices is None
    assert config.action_delta_indices == [0]
    assert _config(chunk_size=5, n_action_steps=2).action_delta_indices == [0, 1, 2, 3, 4]
    optimizer = config.get_optimizer_preset()
    assert isinstance(optimizer, AdamWConfig)
    assert (optimizer.lr, optimizer.weight_decay) == (config.optimizer_lr, config.optimizer_weight_decay)
    assert config.get_scheduler_preset() is None
    assert {k: v.value for k, v in config.normalization_mapping.items()} == {
        "STATE": "MEAN_STD",
        "ENV": "MEAN_STD",
        "ACTION": "MEAN_STD",
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_obs_steps": 2}, "n_obs_steps=1"),
        ({"chunk_size": 0}, "chunk_size must be at least 1"),
        ({"chunk_size": 4, "n_action_steps": 5}, "between 1 and chunk_size"),
        ({"n_action_steps": 0}, "between 1 and chunk_size"),
        ({"hidden_dims": ()}, "at least one layer"),
        ({"hidden_dims": (32, 0)}, "at least one layer"),
        ({"activation": "tanh"}, "activation must be one of"),
        ({"dropout": 1.0}, "dropout must be in"),
        ({"dropout": -0.1}, "dropout must be in"),
        ({"loss": "huber"}, "loss must be one of"),
    ],
)
def test_bad_hyperparameters_are_refused_with_the_flag_to_fix(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_features_need_state_and_action_and_refuse_cameras() -> None:
    from lerobot.configs.types import FeatureType, PolicyFeature

    no_state = _config()
    del no_state.input_features["observation.state"]
    with pytest.raises(ValueError, match=r"needs `observation.state`"):
        no_state.validate_features()
    no_action = _config(output_features={})
    with pytest.raises(ValueError, match="needs an `action` output"):
        no_action.validate_features()
    camera = _config()
    camera.input_features["observation.images.front"] = PolicyFeature(
        type=FeatureType.VISUAL, shape=(3, 8, 8)
    )
    with pytest.raises(ValueError, match=r"camera inputs \(observation.images.front\).*--cameras none"):
        camera.validate_features()
    extra = _config()
    extra.input_features["observation.velocity"] = PolicyFeature(type=FeatureType.STATE, shape=(6,))
    with pytest.raises(ValueError, match=r"other inputs too \(observation.velocity\)"):
        extra.validate_features()
    state_only = _config()
    del state_only.input_features["observation.environment_state"]
    state_only.validate_features()  # object poses are optional


def test_the_network_reads_state_then_object_poses_and_sizes_itself_from_the_features() -> None:
    import torch

    policy = _policy(hidden_dims=(32, 16), activation="gelu", dropout=0.1, chunk_size=3, n_action_steps=3)
    assert policy.input_keys == ("observation.state", "observation.environment_state")
    linears = [m for m in policy.network if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (JOINTS + ENV, 32),
        (32, 16),
        (16, 3 * JOINTS),
    ]
    assert any(isinstance(m, torch.nn.GELU) for m in policy.network)
    assert any(isinstance(m, torch.nn.Dropout) for m in policy.network)
    assert not any(isinstance(m, torch.nn.Dropout) for m in _policy().network)  # dropout 0: no layer
    chunk = policy.predict_action_chunk(_batch(5))
    assert chunk.shape == (5, 3, JOINTS)


@pytest.mark.parametrize("loss", ["mse", "l1"])
def test_training_fits_a_learnable_mapping(loss: str) -> None:
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # a tiny model: one thread is fastest and keeps the slow job short
    try:
        _fit(loss)
    finally:
        torch.set_num_threads(threads)


def _fit(loss: str) -> None:
    import torch

    policy = _policy(loss=loss, chunk_size=2, n_action_steps=2, hidden_dims=(64,))
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=3e-3)
    batch = _batch(256, chunk=2)
    policy.train()
    first, info = policy.forward(batch)
    assert set(info) == {f"{loss}_loss"}
    losses = []
    for _ in range(200):
        optimizer.zero_grad()
        value, _ = policy.forward(batch)
        value.backward()
        optimizer.step()
        losses.append(float(value.detach()))
    assert min(losses[-20:]) < 0.05 * float(first.detach()), (float(first.detach()), losses[::50])


def test_padded_chunk_steps_do_not_count_in_the_loss() -> None:
    import torch

    policy = _policy(chunk_size=3, n_action_steps=3)
    batch = _batch(4, chunk=3)
    with torch.no_grad():
        clean, _ = policy.forward(batch)
    padded = dict(batch)
    padded["action"] = batch["action"].clone()
    padded["action"][:, 2] = 1e6  # targets past the episode's end are copies; here they are absurd
    padded["action_is_pad"] = batch["action_is_pad"].clone()
    padded["action_is_pad"][:, 2] = True
    with torch.no_grad():
        masked, _ = policy.forward(padded)
    first_two = dict(batch)
    first_two["action_is_pad"] = padded["action_is_pad"]
    with torch.no_grad():
        reference, _ = policy.forward(first_two)
    assert float(masked) == pytest.approx(float(reference))
    assert float(masked) < 1e3  # the absurd targets were ignored
    assert float(clean) != pytest.approx(float(masked))  # and the mask did drop a step


def test_select_action_plays_each_chunk_from_a_queue_and_reset_clears_it() -> None:
    policy = _policy(chunk_size=4, n_action_steps=2)
    calls: list[int] = []
    predict = policy.predict_action_chunk

    def counting(batch: dict[str, Any], **kwargs: Any) -> Any:
        calls.append(1)
        return predict(batch, **kwargs)

    policy.predict_action_chunk = counting
    batch = _batch(2)
    chunk = predict(batch)
    first = policy.select_action(batch)
    second = policy.select_action(batch)
    assert first.shape == (2, JOINTS)
    assert np.allclose(first.numpy(), chunk[:, 0].numpy())
    assert np.allclose(second.numpy(), chunk[:, 1].numpy())
    assert len(calls) == 1
    policy.select_action(batch)
    assert len(calls) == 2  # two actions played: predict again
    policy.reset()
    policy.select_action(batch)
    assert len(calls) == 3  # the queue was cleared
    policy.drop_queued_actions()  # LeRobot's own queue hook finds the queue too
    policy.select_action(batch)
    assert len(calls) == 4


def test_a_saved_checkpoint_loads_through_compat_in_a_fresh_process(tmp_path: Path) -> None:
    """`benchtop grade` loads checkpoints in spawned workers that never imported the plugin themselves."""
    from benchtop_tiny_policies import save_tiny_mlp

    from benchtop_core.compat import load_policy, read_policy_card

    folder = save_tiny_mlp(tmp_path / "pretrained_model", chunk_size=2)
    card = read_policy_card(folder)
    assert card.policy_type == "benchtop_mlp"
    assert [(f.name, f.kind) for f in card.inputs] == [
        ("observation.state", "state"),
        ("observation.environment_state", "environment_state"),
    ]
    assert (card.action_shape, card.n_action_steps) == ((JOINTS,), 2)

    policy = load_policy(folder)
    observation = {
        "agent_pos": np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], np.float32),
        "environment_state": np.linspace(-0.2, 0.2, ENV, dtype=np.float32),
    }
    policy.reset(seed=0)
    actions = np.stack([policy.act(observation) for _ in range(4)])
    assert actions.shape == (4, JOINTS)
    assert actions.dtype == np.float32
    assert np.isfinite(actions).all()
    # Same observation, deterministic MLP, chunks of 2: the queue plays a whole chunk, then predicts again.
    assert np.allclose(actions[0], actions[2])
    assert np.allclose(actions[1], actions[3])
    assert not np.allclose(actions[0], actions[1])

    code = (
        "import sys; import numpy as np; from benchtop_core.compat import load_policy; "
        "p = load_policy(sys.argv[1]); p.reset(seed=0); "
        "a = p.act({'agent_pos': np.zeros(6, np.float32), 'environment_state': np.zeros(14, np.float32)}); "
        "print(p.card.policy_type, a.shape)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(folder)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("benchtop_mlp (6,)")
