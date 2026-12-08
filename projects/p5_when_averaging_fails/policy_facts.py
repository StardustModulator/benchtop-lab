# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Print the LeRobot defaults chapter 4 quotes for ACT and Diffusion Policy, read from the installed LeRobot.

    uv run python policy_facts.py

The P5 recipe overrides some of them; chapter 5 shows its exact flags. The last lines count the parameters
of a Diffusion Policy for chapter 5's CPU path (the joint state and `obstacle_place`'s 21 environment-state
numbers, no camera), with LeRobot's default U-Net and with a smaller one.
"""

from __future__ import annotations

import inspect

import lerobot
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACT
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

act, diffusion = ACTConfig(), DiffusionConfig()
source = inspect.getsource(ACT.forward)
zero_latent = "torch.zeros([batch_size, self.config.latent_dim]" in source and "self.training" in source


def row(name: str, value: object, meaning: str) -> None:
    """One aligned line: the setting, its value and what it means."""
    print(f"  {name:<20} {value!s:<8} {meaning}")


print(f"LeRobot {lerobot.__version__}")
print("ACT")
row("chunk_size", act.chunk_size, "actions predicted per call")
row("n_action_steps", act.n_action_steps, "actions executed before the next call")
row("use_vae", act.use_vae, "train with the variational (CVAE) encoder")
row("latent_dim", act.latent_dim, "size of the latent z")
row("kl_weight", act.kl_weight, "weight of the KL term in the loss")
print(
    f"  latent at inference  {'zeros' if zero_latent else 'other'}    z when the policy acts (not training)"
)
print("Diffusion Policy")
row("n_obs_steps", diffusion.n_obs_steps, "observations the policy sees per call")
row("horizon", diffusion.horizon, "actions denoised per call")
row("n_action_steps", diffusion.n_action_steps, "actions executed before the next call")
row("noise_scheduler_type", diffusion.noise_scheduler_type, "training and sampling scheme")
row("num_train_timesteps", diffusion.num_train_timesteps, "noise levels in training")
row("num_inference_steps", diffusion.num_inference_steps, "denoising steps per call (None: all of them)")
row("prediction_type", diffusion.prediction_type, "what the network predicts")

STATE_ONLY = {
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
    "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(21,)),
}
ACTION = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
print("Diffusion Policy from the joint state and object poses (chapter 5's CPU path)")
for dims in (diffusion.down_dims, (128, 256, 512)):
    config = DiffusionConfig(down_dims=dims, input_features=STATE_ONLY, output_features=ACTION, device="cpu")
    millions = sum(p.numel() for p in DiffusionPolicy(config).parameters()) / 1e6
    label = "(the default)" if dims == diffusion.down_dims else "(smaller)"
    print(f"  down_dims {list(dims)!s:<18} {millions:6.1f} M parameters {label}")
