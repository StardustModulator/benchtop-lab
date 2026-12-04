# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_mlp`: a plain MLP behavior-cloning policy, as a LeRobot "bring your own policy" plugin (ADR-007).

P3's first policy. It maps the current joint positions (`observation.state`) and, when the dataset has them,
the object poses (`observation.environment_state`) to the next joint targets through a few fully connected
layers, trained with a mean-squared error on normalised actions. There are no images, no transformer and no
latent variable, which is the point: it is the baseline whose compounding error ACT's action chunks are
measured against.

Importing this package registers the `benchtop_mlp` policy type with LeRobot, so the stock commands use it
once they are told where it lives (LeRobot imports the package and its modules from that flag):

```bash
lerobot-train --policy.type=benchtop_mlp --policy.discover_packages_path=benchtop_core.policies.mlp ...
lerobot-eval --policy.path=CHECKPOINT --policy.discover_packages_path=benchtop_core.policies.mlp ...
```

`benchtop grade` and `benchtop_core.compat.load_policy` register it themselves. LeRobot finds the model and
its processors by naming convention: `configuration_mlp.BenchtopMlpConfig` (the registered config),
`modeling_mlp.BenchtopMlpPolicy` and `processor_mlp.make_benchtop_mlp_pre_post_processors`.
"""

from benchtop_core.policies.mlp.configuration_mlp import POLICY_TYPE, BenchtopMlpConfig

__all__ = ["POLICY_TYPE", "BenchtopMlpConfig"]
