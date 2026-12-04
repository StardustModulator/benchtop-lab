# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Pre- and post-processors of the `benchtop_mlp` policy (LeRobot finds this function by its name)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from benchtop_core.policies._relative import make_pipelines

if TYPE_CHECKING:
    import torch

    from benchtop_core.policies.mlp.configuration_mlp import BenchtopMlpConfig

__all__ = ["make_benchtop_mlp_pre_post_processors"]


def make_benchtop_mlp_pre_post_processors(
    config: BenchtopMlpConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[Any, Any]:
    """LeRobot's standard pipelines, as ACT uses them, with optional state-relative actions.

    The pre-processor renames, batches, moves to the policy's device and normalises the state, object poses
    and actions with the dataset's statistics; the post-processor turns the predicted actions back into
    degrees (gripper 0–100) on the CPU. Both are saved next to the weights, so a checkpoint carries its own
    normalisation. With `use_relative_actions`, training targets become offsets from the current state and
    the post-processor adds the state a chunk started from back (`benchtop_core.policies._relative`).

    Args:
        config: The policy configuration (its `normalization_mapping`, features and relative-action fields).
        dataset_stats: The training dataset's statistics (`meta/stats.json`).

    Returns:
        The pre-processor and post-processor pipelines.
    """
    return make_pipelines(config, dataset_stats)
