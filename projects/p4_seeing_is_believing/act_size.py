# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P4 chapter 2: build LeRobot's ACT for two 128 x 128 cameras and count what it is made of.

Run from the project folder: `uv run python act_size.py`. Nothing is trained or downloaded.
"""

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

image = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128))
config = ACTConfig(
    input_features={
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        "observation.images.front": image,
        "observation.images.wrist": image,
    },
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    chunk_size=50,
    n_action_steps=50,
    pretrained_backbone_weights=None,
)
model = ACTPolicy(config).model


def count(module: torch.nn.Module) -> int:
    """Number of parameters in `module`."""
    return sum(p.numel() for p in module.parameters())


print(f"whole policy     {count(model) / 1e6:5.1f} M parameters")
print(f"ResNet-18 trunk  {count(model.backbone) / 1e6:5.1f} M")
features = model.backbone(torch.zeros(1, 3, 128, 128))["feature_map"]
print(
    f"one 128x128 image -> feature map {tuple(features.shape[1:])}"
    f" = {features.shape[2] * features.shape[3]} tokens of {config.dim_model} numbers after projection"
)
