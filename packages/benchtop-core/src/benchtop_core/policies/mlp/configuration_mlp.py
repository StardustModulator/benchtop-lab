# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Configuration of the `benchtop_mlp` policy, registered with LeRobot's policy-config registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig

POLICY_TYPE: Final = "benchtop_mlp"
"""The name LeRobot knows the policy by: `--policy.type=benchtop_mlp`, `"type"` in a checkpoint's config."""

LOSSES: Final = ("mse", "l1")
"""Training losses on normalised actions. MSE is the textbook behavior-cloning regression (P5 shows what its
averaging does to two-route demonstrations); L1 is what ACT uses, for a like-for-like comparison."""

ACTIVATIONS: Final = ("relu", "gelu")


def _default_normalization() -> dict[str, NormalizationMode]:
    # ENV is normalised too: object positions vary by centimetres around a fixed offset, which an unnormalised
    # input would hide from the first layer. Images are not an input of this policy.
    return {
        "STATE": NormalizationMode.MEAN_STD,
        "ENV": NormalizationMode.MEAN_STD,
        "ACTION": NormalizationMode.MEAN_STD,
    }


@PreTrainedConfig.register_subclass(POLICY_TYPE)
@dataclass
class BenchtopMlpConfig(PreTrainedConfig):  # type: ignore[misc]  # LeRobot ships no type information
    """A multilayer perceptron from the current state (and object poses) to the next joint targets.

    Every field can be set from LeRobot's command line as `--policy.<field>=<value>`.

    Attributes:
        n_obs_steps: Observation steps the policy reads. Only the current step (1) is supported: the MLP has
            no memory, by design.
        chunk_size: Actions predicted per forward pass. 1 is plain behavior cloning; larger values make the
            MLP predict a chunk, as ACT does, for experiments with action chunking.
        n_action_steps: Actions of each predicted chunk that run before the policy predicts again
            (1 ≤ `n_action_steps` ≤ `chunk_size`).
        hidden_dims: Width of each hidden layer, input side first.
        activation: `relu` or `gelu`, after every hidden layer.
        dropout: Dropout probability after every hidden layer during training (0 turns it off).
        loss: `mse` or `l1`, on normalised actions, averaged over the action dimensions and the chunk steps
            that lie inside the episode.
        normalization_mapping: Normalisation per LeRobot feature type; state, object poses and actions use
            the dataset's mean and standard deviation.
        optimizer_lr: AdamW learning rate.
        optimizer_weight_decay: AdamW weight decay.
    """

    n_obs_steps: int = 1
    chunk_size: int = 1
    n_action_steps: int = 1
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    activation: str = "relu"
    dropout: float = 0.0
    loss: str = "mse"
    normalization_mapping: dict[str, NormalizationMode] = field(default_factory=_default_normalization)
    optimizer_lr: float = 1e-3
    optimizer_weight_decay: float = 1e-4

    def __post_init__(self) -> None:
        """Check the hyperparameters, then let LeRobot settle the device.

        Raises:
            ValueError: If a value is out of range; the message names the flag to change.
        """
        super().__post_init__()
        if self.n_obs_steps != 1:
            raise ValueError(
                f"benchtop_mlp reads only the current observation, got n_obs_steps={self.n_obs_steps}. "
                "Set --policy.n_obs_steps=1 (an MLP has no memory; ACT or Diffusion read history)."
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {self.chunk_size}.")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(
                f"n_action_steps must be between 1 and chunk_size ({self.chunk_size}), got "
                f"{self.n_action_steps}: the policy cannot play more actions than it predicts."
            )
        if not self.hidden_dims or any(width < 1 for width in self.hidden_dims):
            raise ValueError(
                f"hidden_dims needs at least one layer, each at least 1 wide, got {list(self.hidden_dims)}."
            )
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}, got {self.activation!r}.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {list(LOSSES)}, got {self.loss!r}.")

    @property
    def observation_delta_indices(self) -> None:
        """Only the current observation is loaded for each training sample."""
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        """The current action and the `chunk_size - 1` after it are the training target."""
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """Behavior cloning does not use rewards."""
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        """AdamW with this config's learning rate and weight decay (what `lerobot-train` uses by default)."""
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

    def get_scheduler_preset(self) -> None:
        """A constant learning rate."""
        return None

    def validate_features(self) -> None:
        """Check the inputs and output LeRobot derived from the dataset.

        Raises:
            ValueError: If there is no state input or no action, or the dataset has camera or other inputs.
        """
        if self.robot_state_feature is None:
            raise ValueError(
                "benchtop_mlp needs `observation.state` among the inputs; the dataset has none. "
                "Record with `benchtop demo TASK --cameras none`, which stores the joint positions."
            )
        if self.action_feature is None:
            raise ValueError("benchtop_mlp needs an `action` output; the dataset has none.")
        known = {"observation.state", "observation.environment_state", *self.image_features}
        unknown = sorted(set(self.input_features) - known)
        if unknown:
            raise ValueError(
                f"benchtop_mlp reads `observation.state` and `observation.environment_state` only, but the "
                f"dataset has other inputs too ({', '.join(unknown)}). Record with `benchtop demo TASK "
                "--cameras none`, or train a policy that reads them."
            )
        if self.image_features:
            names = ", ".join(sorted(self.image_features))
            raise ValueError(
                f"benchtop_mlp reads state only, but the dataset has camera inputs ({names}). "
                "Record a state-only dataset with `benchtop demo TASK --cameras none`, or train ACT or "
                "Diffusion, which read images."
            )
