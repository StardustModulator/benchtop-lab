# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Pre- and post-processors of the `benchtop_mlp` policy (LeRobot finds this function by its name)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lerobot.processor.factory import make_default_pre_post_processors

if TYPE_CHECKING:
    import torch

    from benchtop_core.policies.mlp.configuration_mlp import BenchtopMlpConfig

__all__ = ["make_benchtop_mlp_pre_post_processors"]


def make_benchtop_mlp_pre_post_processors(
    config: BenchtopMlpConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[Any, Any]:
    """LeRobot's standard pipelines, as ACT uses them.

    The pre-processor renames, batches, moves to the policy's device and normalises the state, object poses
    and actions with the dataset's statistics; the post-processor turns the predicted actions back into
    degrees (gripper 0–100) on the CPU. Both are saved next to the weights, so a checkpoint carries its own
    normalisation.

    Args:
        config: The policy configuration (its `normalization_mapping` and features).
        dataset_stats: The training dataset's statistics (`meta/stats.json`).

    Returns:
        The pre-processor and post-processor pipelines.
    """
    pipelines: tuple[Any, Any] = make_default_pre_post_processors(
        config, dataset_stats, normalizer_device=config.device
    )
    return pipelines
