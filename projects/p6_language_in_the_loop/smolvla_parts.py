# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6 chapters 3 to 5: what SmolVLA is made of in the installed LeRobot, and what a LoRA adapter costs.

Run from the project folder: `uv run python smolvla_parts.py`. It reads the defaults of LeRobot's
`SmolVLAConfig` and `PeftConfig` (the `--policy.*` and `--peft.*` flags of `lerobot-train`), SmolVLA's
default LoRA targets, and builds LeRobot's learning-rate schedule for the recipe's run on one dummy weight.
No model is built, trained or downloaded, so it needs neither a GPU nor LeRobot's `smolvla` extra.
"""

from __future__ import annotations

import logging
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Final

import torch
from lerobot.configs.default import PeftConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

if TYPE_CHECKING:
    from lerobot.optim.schedulers import LRSchedulerConfig

RECIPE_STEPS: Final = 10_000
"""Training steps of the P6 notebook recipe (`benchtop_lab.notebooks.get_recipe("p6_smolvla").steps`)."""


def row(name: str, value: str) -> None:
    """One aligned line of the table."""
    print(f"  {name:<24}{value}")


def main() -> None:
    """Print the configuration and the LoRA arithmetic."""
    config = SmolVLAConfig(device="cpu")
    peft = PeftConfig()
    optimizer, scheduler = config.get_optimizer_preset(), config.get_scheduler_preset()

    print(f"SmolVLA in LeRobot {version('lerobot')} (SmolVLAConfig defaults; nothing downloaded)")
    row("backbone", f"{config.vlm_model_name}, first {config.num_vlm_layers} layers")
    row("images", "resized with padding to {} × {} pixels".format(*config.resize_imgs_with_padding))
    row(
        "language",
        f"at most {config.tokenizer_max_length} tokens, padded to the {config.pad_language_to} in the batch",
    )
    row("state", f"padded to {config.max_state_dim} numbers, projected to one token")
    row(
        "action expert",
        f"{config.expert_width_multiplier} × the backbone's width; "
        f"{config.attention_mode.replace('_attn', '-attention')}, self-attention every "
        f"{config.self_attn_every_n_layers} layers",
    )
    row(
        "actions",
        f"chunks of {config.chunk_size}, {config.n_action_steps} executed; "
        f"{config.num_steps} flow-matching steps per chunk",
    )
    row(
        "trained",
        f"vision encoder frozen: {config.freeze_vision_encoder} · expert only: {config.train_expert_only} · "
        f"state projection: {config.train_state_proj}",
    )
    row(
        "optimiser",
        f"AdamW, learning rate {optimizer.lr:g}, warm-up {scheduler.num_warmup_steps:,} steps, "
        f"cosine decay over {scheduler.num_decay_steps:,}",
    )
    print()
    print(f"LoRA through --peft.* (PeftConfig defaults: method {peft.method_type}, rank r = {peft.r})")
    side = 1_000
    full = side * side
    row(f"{side:,} × {side:,} matrix", f"{full:>9,} parameters to fine-tune in full (an example size)")
    for rank in (4, peft.r, 64):
        adapter = rank * (side + side)
        row(
            f"LoRA, r = {rank}", f"{adapter:>9,} = {rank} × ({side:,} + {side:,}), {adapter / full:.1%} of it"
        )
    targets = default_lora_targets()
    print()
    print("LoRA targets when --peft.target_modules is unset (SmolVLA's default, a regular expression)")
    print(f"  {targets['target_modules']}")
    print(f"  trained in full beside them: {', '.join(targets['modules_to_save']) or 'nothing'}")
    print()
    print(
        f"The schedule on the P6 recipe's {RECIPE_STEPS:,}-step run (what LeRobot logs when training starts)"
    )
    for message in scheduler_log(scheduler, RECIPE_STEPS):
        print(f"  {message}")


def scheduler_log(scheduler: LRSchedulerConfig, steps: int) -> list[str]:
    """What LeRobot's scheduler logs when it is built for a run of `steps` steps (one dummy weight)."""
    messages: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    root = logging.getLogger()
    handlers, level = root.handlers, root.level
    root.handlers, root.level = [Keep(level=logging.INFO)], logging.INFO  # keep stderr quiet
    try:
        scheduler.build(torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-4), steps)
    finally:
        root.handlers, root.level = handlers, level
    return messages


def default_lora_targets() -> dict[str, Any]:
    """The layers `lerobot-train` puts LoRA adapters on for SmolVLA when `--peft.target_modules` is unset.

    The method reads no instance state, so it is called on the class: building a `SmolVLAPolicy` would
    need the `smolvla` extra and 450 million parameters.
    """
    targets: dict[str, Any] = SmolVLAPolicy._get_default_peft_targets(None)
    return targets


if __name__ == "__main__":
    main()
