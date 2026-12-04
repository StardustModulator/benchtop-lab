# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
r"""`benchtop_act`: LeRobot's ACT with optional state-relative actions, as a "bring your own policy" plugin.

The model is LeRobot's `ACTPolicy` unchanged; the plugin adds what LeRobot 0.7's ACT config lacks, the
`use_relative_actions` switch its newer policies have, so ACT can be trained on offsets from the state a
chunk starts from (`benchtop_core.policies._relative`, ADR-048). With the switch off it is plain ACT.

```bash
lerobot-train --policy.type=benchtop_act --policy.use_relative_actions=true \
    --policy.discover_packages_path=benchtop_core.policies.act ...
```

`benchtop grade` and `benchtop_core.compat.load_policy` register it themselves. LeRobot finds the model and
its processors by naming convention: `configuration_act.BenchtopActConfig`, `modeling_act.BenchtopActPolicy`
and `processor_act.make_benchtop_act_pre_post_processors`.
"""

from benchtop_core.policies.act.configuration_act import POLICY_TYPE, BenchtopActConfig

__all__ = ["POLICY_TYPE", "BenchtopActConfig"]
