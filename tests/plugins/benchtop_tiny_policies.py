# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiny, randomly initialised LeRobot checkpoints for tests (S26).

Each builder saves a real `pretrained_model/` folder (config, safetensors weights and both processor
pipelines with normalisation statistics), exactly as `lerobot-train` would, but with a model small enough to
build in about a second. Nothing is downloaded: image backbones start from random weights.

Tests import this module by name (`tests/plugins` is on pytest's `pythonpath`) and only inside tests marked
`slow`, because importing torch and LeRobot takes several seconds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    import torch

__all__ = [
    "save_holding_act",
    "save_tiny_act",
    "save_tiny_benchtop_act",
    "save_tiny_diffusion",
    "save_tiny_mlp",
]

JOINTS = 6
JOINT_KEYS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
"""Action names in SO-101 order (`relative_exclude_joints` matches the gripper by name)."""
_HOLD_CHUNK = 10


def save_tiny_act(
    out: Path,
    *,
    environment_state: int | None = None,
    cameras: Mapping[str, tuple[int, int]] | None = None,
    state: bool = True,
    action_shape: tuple[int, ...] = (JOINTS,),
    chunk_size: int = 4,
    seed: int = 0,
) -> Path:
    """Save a tiny ACT checkpoint to `out` and return `out`.

    Args:
        out: The folder to write (created if missing).
        environment_state: Width of `observation.environment_state`, or `None` for no such input.
        cameras: Policy-side camera name to `(height, width)`, for `observation.images.<name>` inputs.
        state: Whether the policy reads `observation.state`.
        action_shape: The declared action shape (an SO-101 policy uses `(6,)`).
        chunk_size: Actions per prediction; the policy plays all of them (`n_action_steps`).
        seed: Seeds the random weights.
    """
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    config = ACTConfig(
        **_features(environment_state, cameras, state, action_shape),
        device="cpu",
        push_to_hub=False,
        pretrained_backbone_weights=None,
        use_vae=False,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
    )
    return _save(ACTPolicy, config, out, seed)


def save_holding_act(out: Path, pose: Sequence[float], *, environment_state: int) -> Path:
    """Save a tiny ACT checkpoint that always commands one joint pose, and return `out`.

    The weights are random except the action head: its weights are zeroed and its bias is set to `pose`
    in normalised units, so every action the saved post-processor returns is `pose`, whatever the
    observation. A real checkpoint that holds a target pose succeeds exactly on the seeds whose goal that
    pose reaches, which makes a deterministic policy with a known, mixed success pattern (S30 cross-check).

    Args:
        out: The folder to write (created if missing).
        pose: Six joint targets in LeRobot units (degrees, gripper 0-100).
        environment_state: Width of `observation.environment_state` (ACT needs an image or this input).
    """
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    if len(pose) != JOINTS:
        raise ValueError(f"A pose has {JOINTS} joint targets, got {len(pose)}.")
    config = ACTConfig(
        **_features(environment_state, None, True, (JOINTS,)),
        device="cpu",
        push_to_hub=False,
        pretrained_backbone_weights=None,
        use_vae=False,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        chunk_size=_HOLD_CHUNK,
        n_action_steps=_HOLD_CHUNK,
    )

    def hold(policy: torch.nn.Module) -> None:
        stats = _stats(config)["action"]
        mean, std = cast("torch.Tensor", stats["mean"]), cast("torch.Tensor", stats["std"])
        head = cast("torch.nn.Linear", policy.get_submodule("model.action_head"))
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_((torch.tensor(pose, dtype=torch.float32) - mean) / std)

    return _save(ACTPolicy, config, out, 0, edit=hold)


def save_tiny_mlp(
    out: Path,
    *,
    environment_state: int | None = 14,
    chunk_size: int = 1,
    seed: int = 0,
    relative: bool = False,
) -> Path:
    """Save a tiny `benchtop_mlp` checkpoint (S37's plugin, ADR-007) to `out` and return `out`.

    Args:
        out: The folder to write (created if missing).
        environment_state: Width of `observation.environment_state` (`pick_place`: 14), or `None`.
        chunk_size: Actions per prediction; the policy plays all of them (`n_action_steps`).
        seed: Seeds the random weights.
        relative: Predict offsets from the state (`use_relative_actions`, S38; the gripper stays absolute).
    """
    from benchtop_core.policies.mlp.configuration_mlp import BenchtopMlpConfig
    from benchtop_core.policies.mlp.modeling_mlp import BenchtopMlpPolicy

    features: Any = _features(environment_state, None, True, (JOINTS,))
    config = BenchtopMlpConfig(
        **features,
        device="cpu",
        push_to_hub=False,
        hidden_dims=(16, 16),
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        use_relative_actions=relative,
        action_feature_names=list(JOINT_KEYS) if relative else None,
    )
    return _save(BenchtopMlpPolicy, config, out, seed)


def save_tiny_benchtop_act(
    out: Path, *, environment_state: int = 14, chunk_size: int = 3, seed: int = 0
) -> Path:
    """Save a tiny `benchtop_act` checkpoint with state-relative actions (S38) to `out` and return `out`."""
    from benchtop_core.policies.act.configuration_act import BenchtopActConfig
    from benchtop_core.policies.act.modeling_act import BenchtopActPolicy

    features: Any = _features(environment_state, None, True, (JOINTS,))
    config = BenchtopActConfig(
        **features,
        device="cpu",
        push_to_hub=False,
        pretrained_backbone_weights=None,
        use_vae=False,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        use_relative_actions=True,
        action_feature_names=list(JOINT_KEYS),
    )
    return _save(BenchtopActPolicy, config, out, seed)


def save_tiny_diffusion(
    out: Path,
    *,
    environment_state: int | None = None,
    cameras: Mapping[str, tuple[int, int]] | None = None,
    seed: int = 0,
) -> Path:
    """Save a tiny Diffusion checkpoint (state plus environment state or images) to `out` and return `out`.

    Diffusion needs an image or `environment_state`, and samples its actions from noise, so two episodes
    with different torch seeds act differently.
    """
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    config = DiffusionConfig(
        **_features(environment_state, cameras, True, (JOINTS,)),
        device="cpu",
        push_to_hub=False,
        pretrained_backbone_weights=None,
        use_group_norm=True,
        crop_shape=None,
        down_dims=(16, 32),
        kernel_size=3,
        n_groups=4,
        diffusion_step_embed_dim=16,
        spatial_softmax_num_keypoints=8,
        num_train_timesteps=10,
        num_inference_steps=2,
        n_obs_steps=2,
        horizon=8,
        n_action_steps=4,
    )
    return _save(DiffusionPolicy, config, out, seed)


def _features(
    environment_state: int | None,
    cameras: Mapping[str, tuple[int, int]] | None,
    state: bool,
    action_shape: tuple[int, ...],
) -> dict[str, object]:
    from lerobot.configs.types import FeatureType, PolicyFeature

    inputs: dict[str, PolicyFeature] = {}
    if state:
        inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(JOINTS,))
    if environment_state is not None:
        inputs["observation.environment_state"] = PolicyFeature(
            type=FeatureType.ENV, shape=(environment_state,)
        )
    for name, (height, width) in (cameras or {}).items():
        inputs[f"observation.images.{name}"] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, height, width)
        )
    outputs = {"action": PolicyFeature(type=FeatureType.ACTION, shape=action_shape)}
    return {"input_features": inputs, "output_features": outputs}


def _stats(config: object) -> dict[str, dict[str, object]]:
    """Plausible normalisation statistics, so the saved processors carry real state files."""
    import torch

    stats: dict[str, dict[str, object]] = {}
    features = {**config.input_features, **config.output_features}  # type: ignore[attr-defined]
    for name, feature in features.items():
        shape = tuple(feature.shape)
        if name.startswith("observation.images."):
            shape = (shape[0], 1, 1)
            mean, std, low, high = 0.5, 0.25, 0.0, 1.0
        elif name == "observation.environment_state":
            mean, std, low, high = 0.0, 0.2, -1.0, 1.0
        else:  # joints in degrees, gripper 0-100
            mean, std, low, high = 0.0, 40.0, -110.0, 110.0
        stats[name] = {
            "mean": torch.full(shape, mean),
            "std": torch.full(shape, std),
            "min": torch.full(shape, low),
            "max": torch.full(shape, high),
        }
    return stats


def _save(
    policy_class: type,
    config: object,
    out: Path,
    seed: int,
    *,
    edit: Callable[[torch.nn.Module], None] | None = None,
) -> Path:
    import torch
    from lerobot.policies.factory import make_pre_post_processors

    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    policy = policy_class(config, dataset_stats=_stats(config))
    if edit is not None:
        edit(policy)
    policy.save_pretrained(out)
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=_stats(config))
    preprocessor.save_pretrained(out)
    postprocessor.save_pretrained(out)
    return out
