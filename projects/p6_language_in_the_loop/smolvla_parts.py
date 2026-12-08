# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6 chapters 3 and 4: what SmolVLA is made of in the installed LeRobot, and what a LoRA adapter costs.

Run from the project folder: `uv run python smolvla_parts.py`. It reads the defaults of LeRobot's
`SmolVLAConfig` and `PeftConfig` (the `--policy.*` and `--peft.*` flags of `lerobot-train`); nothing is built,
trained or downloaded, so it needs neither a GPU nor LeRobot's `smolvla` extra.
"""

from __future__ import annotations

from importlib.metadata import version

from lerobot.configs.default import PeftConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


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


if __name__ == "__main__":
    main()
