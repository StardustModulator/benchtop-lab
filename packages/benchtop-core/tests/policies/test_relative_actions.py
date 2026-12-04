# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""State-relative actions in Benchtop Lab's policy plugins (S38, ADR-048): `benchtop_mlp` and `benchtop_act`.

The processors turn training targets into offsets from the current state and add the state a chunk was
predicted from back when acting; `benchtop_core.compat` holds that anchor until the chunk has been played.
Every test imports torch and LeRobot, so the module is `slow`.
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
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos"]
NAMES += ["gripper.pos"]


def _features() -> dict[str, Any]:
    from lerobot.configs.types import FeatureType, PolicyFeature

    return {
        "input_features": {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(JOINTS,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(ENV,)),
        },
        "output_features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(JOINTS,))},
    }


def _mlp_config(**overrides: Any) -> Any:
    from benchtop_core.policies.mlp import BenchtopMlpConfig

    return BenchtopMlpConfig(**{**_features(), "device": "cpu", "push_to_hub": False, **overrides})


def _unit_stats() -> dict[str, dict[str, Any]]:
    """Mean 0, standard deviation 1: normalisation leaves values unchanged, so offsets can be read off."""
    import torch

    shapes = {"observation.state": JOINTS, "observation.environment_state": ENV, "action": JOINTS}
    return {
        key: {"mean": torch.zeros(n), "std": torch.ones(n), "min": -torch.ones(n), "max": torch.ones(n)}
        for key, n in shapes.items()
    }


def _transition(state: Any, action: Any) -> dict[str, Any]:
    import torch

    return {
        "observation.state": state,
        "observation.environment_state": torch.zeros(state.shape[0], ENV),
        "action": action,
    }


def test_lerobot_finds_benchtop_act_by_name_and_it_is_plain_act_by_default() -> None:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import get_policy_class

    import benchtop_core.policies.act as plugin
    from benchtop_core.policies.act.processor_act import make_benchtop_act_pre_post_processors

    assert plugin.POLICY_TYPE == "benchtop_act"
    assert "benchtop_act" in PreTrainedConfig.get_known_choices()
    policy_class = get_policy_class("benchtop_act")
    assert issubclass(policy_class, ACTPolicy)
    assert policy_class.name == "benchtop_act"
    config = plugin.BenchtopActConfig(**_features(), device="cpu", push_to_hub=False)
    assert (config.type, config.use_relative_actions, config.relative_exclude_joints) == (
        "benchtop_act",
        False,
        ["gripper"],
    )
    assert callable(make_benchtop_act_pre_post_processors)


def test_benchtop_act_refuses_relative_actions_with_temporal_ensembling() -> None:
    from benchtop_core.policies.act import BenchtopActConfig

    with pytest.raises(ValueError, match="temporal ensembling"):
        BenchtopActConfig(use_relative_actions=True, temporal_ensemble_coeff=0.01, n_action_steps=1)
    # Absolute ACT keeps ensembling, as LeRobot's own `act` does.
    BenchtopActConfig(temporal_ensemble_coeff=0.01, n_action_steps=1)


@pytest.mark.parametrize("plugin", ["mlp", "act"])
def test_an_empty_excluded_joint_name_is_refused(plugin: str) -> None:
    from benchtop_core.policies.act import BenchtopActConfig

    make = _mlp_config if plugin == "mlp" else BenchtopActConfig
    with pytest.raises(ValueError, match="empty name"):
        make(relative_exclude_joints=["gripper", " "])


def test_relative_off_matches_lerobots_default_pipelines() -> None:
    import torch
    from lerobot.processor.factory import make_default_pre_post_processors

    from benchtop_core.policies.mlp.processor_mlp import make_benchtop_mlp_pre_post_processors

    config = _mlp_config(chunk_size=3)
    ours = make_benchtop_mlp_pre_post_processors(config, _unit_stats())
    default = make_default_pre_post_processors(config, _unit_stats())
    state = torch.tensor([[10.0, -20.0, 30.0, 5.0, 0.0, 40.0]])
    action = torch.arange(18, dtype=torch.float32).reshape(1, 3, JOINTS)
    a = ours[0](_transition(state, action))
    b = default[0](_transition(state, action))
    assert torch.equal(a["action"], b["action"])
    assert torch.equal(ours[1](a["action"][:, 0]), default[1](b["action"][:, 0]))


def test_relative_on_trains_on_offsets_and_adds_the_anchor_back_except_the_gripper() -> None:
    import torch

    from benchtop_core.policies.mlp.processor_mlp import make_benchtop_mlp_pre_post_processors

    config = _mlp_config(chunk_size=2, use_relative_actions=True, action_feature_names=NAMES)
    pre, post = make_benchtop_mlp_pre_post_processors(config, _unit_stats())
    state = torch.tensor([[10.0, -20.0, 30.0, 5.0, 0.0, 40.0]])
    action = torch.tensor([[[11.0, -19.0, 29.0, 5.5, 0.0, 0.0], [12.0, -18.0, 28.0, 6.0, 0.0, 0.0]]])
    out = pre(_transition(state, action))
    expected = action - state.unsqueeze(1)
    expected[..., 5] = action[..., 5]  # the gripper's command stays absolute
    assert torch.allclose(out["action"], expected)
    # Acting: the post-processor adds the state the pre-processor saw last.
    restored = post(out["action"][:, 1])
    assert torch.allclose(restored, action[:, 1])


def test_without_joint_names_every_dimension_is_relative() -> None:
    """LeRobot fills `action_feature_names` from the dataset; without it no joint can be excluded."""
    import torch

    from benchtop_core.policies.mlp.processor_mlp import make_benchtop_mlp_pre_post_processors

    pre, _ = make_benchtop_mlp_pre_post_processors(_mlp_config(use_relative_actions=True), _unit_stats())
    state = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 60.0]])
    action = torch.tensor([[[2.0, 2.0, 2.0, 2.0, 2.0, 2.0]]])
    assert torch.allclose(pre(_transition(state, action))["action"], action - state.unsqueeze(1))


def test_a_relative_checkpoint_holds_its_anchor_until_the_chunk_is_played(tmp_path: Path) -> None:
    """Through `benchtop_core.compat`, as `benchtop grade` runs it: offsets add to the chunk's first state.

    The relative and the absolute tiny checkpoints share weights and statistics, so on the same observations
    their arm actions differ by exactly the anchor state and their gripper actions not at all.
    """
    from benchtop_tiny_policies import save_tiny_mlp

    from benchtop_core.compat import load_policy

    relative = load_policy(save_tiny_mlp(tmp_path / "relative", chunk_size=3, relative=True))
    absolute = load_policy(save_tiny_mlp(tmp_path / "absolute", chunk_size=3))
    env = np.linspace(-0.2, 0.2, ENV, dtype=np.float32)
    first = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], np.float32)
    moved = first + np.array([5.0, -5.0, 5.0, -5.0, 5.0, 10.0], np.float32)
    states = [first, moved, moved, moved]

    def play(policy: Any) -> np.ndarray[Any, Any]:
        policy.reset(seed=0)
        return np.stack([policy.act({"agent_pos": s, "environment_state": env}) for s in states])

    rel, abs_ = play(relative), play(absolute)
    # Steps 1-2 play the chunk predicted at step 0, so they keep its anchor although the arm has moved;
    # step 3 predicts a new chunk and anchors on the state it sees.
    anchors = [first, first, first, moved]
    for step, anchor in enumerate(anchors):
        np.testing.assert_allclose(rel[step, :5] - abs_[step, :5], anchor[:5], atol=1e-4)
        assert rel[step, 5] == pytest.approx(abs_[step, 5], abs=1e-4)  # the gripper stays absolute


def test_a_benchtop_act_checkpoint_loads_through_compat_in_a_fresh_process(tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_benchtop_act

    from benchtop_core.compat import read_policy_card

    folder = save_tiny_benchtop_act(tmp_path / "pretrained_model")
    assert read_policy_card(folder).policy_type == "benchtop_act"
    code = (
        "import sys; import numpy as np; from benchtop_core.compat import load_policy; "
        "p = load_policy(sys.argv[1]); p.reset(seed=0); "
        "s = np.array([0, -60, 60, 35, 0, 30], np.float32); "
        "a = p.act({'agent_pos': s, 'environment_state': np.zeros(14, np.float32)}); "
        "print(p.card.policy_type, a.shape, bool(np.isfinite(a).all()))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(folder)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("benchtop_act (6,) True")
