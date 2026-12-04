# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Processor pipelines shared by Benchtop Lab's policy plugins, with optional state-relative actions.

At 30 fps an SO-101 joint target leads the measured joint by a fraction of a degree per step, so an
absolute target is nearly a copy of the state the policy reads, and a regression error of a few tenths of a
degree is as large as the motion itself (S38, ADR-048). A policy trained on *offsets* from the state a chunk
starts from keeps the motion's scale. LeRobot 0.7 ships the two steps that do it
(`RelativeActionsProcessorStep`, `AbsoluteActionsProcessorStep`); this module puts them in LeRobot's
(OpenPI's) order, raw → relative → normalise → model → un-normalise → absolute, and
`benchtop_core.compat` binds the relative step to the policy's action queue (`bind_relative_anchor`), so a
chunk keeps the state it was predicted from until it has been played.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from lerobot.processor.factory import make_default_policy_processor_steps, make_policy_processor_pipelines
from lerobot.processor.relative_action_processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
)

if TYPE_CHECKING:
    import torch

__all__ = ["RelativeActionsConfig", "check_relative_actions", "make_pipelines"]


class RelativeActionsConfig(Protocol):
    """The config fields the pipelines read (both plugins' configs have them)."""

    device: Any
    use_relative_actions: bool
    relative_exclude_joints: list[str]
    action_feature_names: list[str] | None


def make_pipelines(
    config: RelativeActionsConfig, dataset_stats: dict[str, dict[str, torch.Tensor]] | None
) -> tuple[Any, Any]:
    """LeRobot's standard pre- and post-processor, with a relative-action step pair around normalisation.

    The pair is always present and only acts when `config.use_relative_actions` is on, so an absolute
    checkpoint's pipelines behave exactly like LeRobot's default ones.

    Args:
        config: The policy configuration (features, normalisation and the relative-action fields).
        dataset_stats: The training dataset's statistics. With relative actions, the `action` entry must be
            statistics of offsets (`lerobot-edit-dataset --operation.type recompute_stats
            --operation.relative_action true --operation.chunk_size N`, N the policy's `chunk_size`).

    Returns:
        The pre-processor and post-processor pipelines.
    """
    steps = make_default_policy_processor_steps(config, dataset_stats, normalizer_device=config.device)
    relative = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=list(config.relative_exclude_joints),
        action_names=config.action_feature_names,
    )
    pipelines: tuple[Any, Any] = make_policy_processor_pipelines(
        input_steps=[
            steps.rename_observations,
            steps.add_batch_dim,
            steps.to_device,
            relative,
            steps.normalize,
        ],
        output_steps=[
            steps.unnormalize,
            AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative),
            steps.to_cpu,
        ],
    )
    return pipelines


def check_relative_actions(exclude_joints: list[str], *, policy: str) -> None:
    """Refuse an empty joint name in `relative_exclude_joints` (it would match every joint).

    Raises:
        ValueError: If a name is empty or blank.
    """
    if any(not str(name).strip() for name in exclude_joints):
        raise ValueError(
            f"{policy}: relative_exclude_joints has an empty name, which matches every joint. List joint "
            "names such as ['gripper'], or [] to make every joint relative."
        )
