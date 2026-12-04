# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `benchtop_mlp` model: normalised state in, a chunk of normalised joint targets out."""

from __future__ import annotations

from collections import deque
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812  (PyTorch's convention)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from torch import Tensor, nn

from benchtop_core.policies.mlp.configuration_mlp import POLICY_TYPE, BenchtopMlpConfig

__all__ = ["BenchtopMlpPolicy"]

_PAD_KEY = "action_is_pad"
"""Set by LeRobot's data loader: which chunk steps fall after the episode's end (their targets are copies)."""


class BenchtopMlpPolicy(PreTrainedPolicy):  # type: ignore[misc]  # LeRobot ships no type information
    """Behavior cloning with a multilayer perceptron (P3's first policy).

    The inputs are concatenated in a fixed order, `observation.state` then `observation.environment_state`
    (when the dataset has it), both already normalised by the pre-processor. The network predicts
    `chunk_size` actions at once; `select_action` plays the first `n_action_steps` of each prediction from a
    queue.
    """

    config_class = BenchtopMlpConfig
    name = POLICY_TYPE

    def __init__(self, config: BenchtopMlpConfig, **kwargs: Any) -> None:  # noqa: ANN401
        """Build the network for the features in `config`.

        Args:
            config: The policy configuration, with `input_features` and `output_features` filled in (LeRobot
                fills them from the dataset).
            **kwargs: What LeRobot's `make_policy` passes besides the config (dataset statistics and
                metadata); the normalisation lives in the processors, so they are not used.
        """
        super().__init__(config)
        config.validate_features()
        self.config: BenchtopMlpConfig = config
        self.input_keys: tuple[str, ...] = tuple(
            key for key in (OBS_STATE, OBS_ENV_STATE) if key in config.input_features
        )
        width = sum(_flat_size(config.input_features[key].shape) for key in self.input_keys)
        self.action_dim = _flat_size(config.action_feature.shape)
        activation: type[nn.Module] = nn.GELU if config.activation == "gelu" else nn.ReLU
        layers: list[nn.Module] = []
        for hidden in config.hidden_dims:
            layers += [nn.Linear(width, hidden), activation()]
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            width = hidden
        layers.append(nn.Linear(width, config.chunk_size * self.action_dim))
        self.network = nn.Sequential(*layers)
        self._action_queue: deque[Tensor] = deque(maxlen=config.n_action_steps)

    def get_optim_params(self) -> Any:  # noqa: ANN401  (an iterator of parameters, as LeRobot expects)
        """All parameters, in one group."""
        return self.parameters()

    def reset(self) -> None:
        """Forget the queued actions; call at the start of every episode."""
        self._action_queue.clear()

    def _predict(self, batch: dict[str, Tensor]) -> Tensor:
        """The network's chunk, shaped (batch, chunk_size, action_dim), in normalised units."""
        inputs = torch.cat([batch[key].flatten(start_dim=1) for key in self.input_keys], dim=-1)
        out: Tensor = self.network(inputs)
        return out.view(inputs.shape[0], self.config.chunk_size, self.action_dim)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:  # noqa: ANN401
        """Predict `chunk_size` actions for each observation in the batch.

        Args:
            batch: Normalised observations, each shaped (batch, ...).
            **kwargs: LeRobot's optional selection arguments (such as `noise`); a deterministic MLP has no
                use for them.

        Returns:
            Normalised actions, shaped (batch, chunk_size, action_dim).
        """
        self.eval()
        return self._predict(batch)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Any) -> Tensor:  # noqa: ANN401
        """Return the next action for each observation, predicting a new chunk when the queue is empty.

        Args:
            batch: Normalised observations, each shaped (batch, ...).
            **kwargs: Passed to `predict_action_chunk`.

        Returns:
            Normalised actions, shaped (batch, action_dim).
        """
        self.eval()
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, **kwargs)[:, : self.config.n_action_steps]
            self._action_queue.extend(chunk.transpose(0, 1))
        return self._action_queue.popleft()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """The training loss for a batch of samples.

        Args:
            batch: Normalised observations and `action` targets shaped (batch, chunk_size, action_dim), with
                `action_is_pad` (batch, chunk_size) marking chunk steps past the episode's end.

        Returns:
            The loss (averaged over the samples, valid chunk steps and action dimensions) and a log entry.
        """
        predicted = self._predict(batch)
        target = batch[ACTION].reshape(predicted.shape)
        if self.config.loss == "l1":
            error = F.l1_loss(predicted, target, reduction="none")
        else:
            error = F.mse_loss(predicted, target, reduction="none")
        pad = batch.get(_PAD_KEY)
        valid = torch.ones_like(error)
        if pad is not None:
            valid = valid * (~pad).unsqueeze(-1).to(error.dtype)
        loss = (error * valid).sum() / valid.sum().clamp_min(1.0)
        return loss, {f"{self.config.loss}_loss": float(loss.item())}


def _flat_size(shape: tuple[int, ...]) -> int:
    size = 1
    for dim in shape:
        size *= int(dim)
    return size
