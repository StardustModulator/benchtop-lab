# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Pre- and post-processors of the `benchtop_act` policy (LeRobot finds this function by its name)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from benchtop_core.policies._relative import make_pipelines

if TYPE_CHECKING:
    import torch

    from benchtop_core.policies.act.configuration_act import BenchtopActConfig

__all__ = ["make_benchtop_act_pre_post_processors"]


def make_benchtop_act_pre_post_processors(
    config: BenchtopActConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[Any, Any]:
    """ACT's pipelines (LeRobot's defaults), with the relative-action step pair of `_relative`.

    Args:
        config: The policy configuration.
        dataset_stats: The training dataset's statistics (`meta/stats.json`).

    Returns:
        The pre-processor and post-processor pipelines.
    """
    return make_pipelines(config, dataset_stats)
