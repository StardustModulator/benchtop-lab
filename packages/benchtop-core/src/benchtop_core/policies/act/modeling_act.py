# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `benchtop_act` model: LeRobot's `ACTPolicy`, registered under the plugin's config."""

from __future__ import annotations

from lerobot.policies.act.modeling_act import ACTPolicy

from benchtop_core.policies.act.configuration_act import POLICY_TYPE, BenchtopActConfig

__all__ = ["BenchtopActPolicy"]


class BenchtopActPolicy(ACTPolicy):  # type: ignore[misc]  # LeRobot ships no type information
    """ACT, unchanged: relative actions live in the processors, so the network is the same as `act`'s."""

    config_class = BenchtopActConfig
    name = POLICY_TYPE
