# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Configuration of the `benchtop_act` policy: LeRobot's `ACTConfig` plus state-relative actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig

from benchtop_core.policies._relative import check_relative_actions

POLICY_TYPE: Final = "benchtop_act"
"""The name LeRobot knows the policy by: `--policy.type=benchtop_act`, `"type"` in a checkpoint's config."""


@PreTrainedConfig.register_subclass(POLICY_TYPE)
@dataclass
class BenchtopActConfig(ACTConfig):  # type: ignore[misc]  # LeRobot ships no type information
    """ACT's configuration (every `--policy.*` flag of `act` works) with three more fields.

    Attributes:
        use_relative_actions: Train on actions relative to the state each chunk starts from and add that
            state back when acting. Needs relative action statistics (`lerobot-edit-dataset
            --operation.type recompute_stats --operation.relative_action true --operation.chunk_size N`
            with N the policy's `chunk_size`).
        relative_exclude_joints: Joints whose actions stay absolute (the gripper's open/close command by
            default), matched by name.
        action_feature_names: The action's joint names, which LeRobot fills from the dataset.
    """

    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    action_feature_names: list[str] | None = None

    def __post_init__(self) -> None:
        """ACT's checks, then the relative-action ones.

        Raises:
            ValueError: If relative actions are combined with temporal ensembling (each step's chunk has its
                own anchor state, so averaging them mixes offsets from different states), or an excluded
                joint name is empty.
        """
        super().__post_init__()
        check_relative_actions(self.relative_exclude_joints, policy=POLICY_TYPE)
        if self.use_relative_actions and self.temporal_ensemble_coeff is not None:
            raise ValueError(
                "benchtop_act cannot combine use_relative_actions with temporal ensembling: every step's "
                "chunk is an offset from a different state. Drop --policy.temporal_ensemble_coeff, or train "
                "with absolute actions."
            )
