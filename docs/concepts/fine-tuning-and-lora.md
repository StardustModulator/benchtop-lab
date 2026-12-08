---
title: Fine-tuning and LoRA
description: Training from scratch, full fine-tuning and partial fine-tuning of a pretrained policy, catastrophic forgetting, and how a low-rank adapter (LoRA) changes a large weight matrix with a small fraction of its parameters.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Fine-tuning and LoRA

A pretrained model knows a lot about images and words and nothing about your arm. Fine-tuning decides how
much of that knowledge you let your few demonstrations change.
{ .lead }

## Terms

Training from scratch
:   Starting every weight from random values and learning everything from your own data.

Pretrained weights
:   Weights learned on a large, general dataset, saved so that others can start from them.

Fine-tuning
:   Continuing to train pretrained weights on a new, usually much smaller dataset. *Full* fine-tuning updates
    every weight; *partial* fine-tuning freezes some and trains the rest.

Frozen
:   A weight the optimiser does not update. A frozen layer still computes; it just does not learn.

Catastrophic forgetting
:   Losing what a pretrained model knew because fine-tuning on a narrow dataset moved its weights too far.

LoRA (low-rank adaptation)
:   Freezing a weight matrix `W` and learning a correction `B A` from two thin matrices of rank *r*, so the
    layer computes `W x + (α / r) · B A x`.

Adapter
:   The small set of extra weights (for LoRA, every `B` and `A`) trained while the base model stays frozen.
    It can be saved on its own, or *merged* into `W` after training.

## Worked example: what LoRA trains

A layer with a 1,000&nbsp;×&nbsp;1,000 matrix has a million weights. A LoRA adapter of rank *r* adds `B`
(1,000&nbsp;×&nbsp;*r*) and `A` (*r*&nbsp;×&nbsp;1,000), so it trains *r*&nbsp;×&nbsp;2,000 weights.
[P6's chapter&nbsp;4](../projects/p6_language_in_the_loop/04-fine-tuning-and-lora.md) prints the arithmetic
with LeRobot&nbsp;0.7's defaults:

| Rank *r* | Trained weights | Share of the matrix |
| ---: | ---: | ---: |
| 4 | 8,000 | 0.8&nbsp;% |
| 16 (LeRobot's default) | 32,000 | 3.2&nbsp;% |
| 64 | 128,000 | 12.8&nbsp;% |

`B` starts at zero, so at the first step the adapted model *is* the pretrained one, and training moves it
only within *r* directions per layer. That is a strong limit on how far it can drift: a built-in guard
against forgetting.

For comparison, LeRobot's default SmolVLA recipe does not use LoRA but freezes the whole vision-language
backbone and trains the action expert in full: 99,880,992 of 450,046,176 parameters, 22&nbsp;%, as measured
for the P6 recipe (`baselines/gpu/memory.json`).

## Why it matters for robot learning

- **Data decides the method.** A few hundred demonstrations can adapt a model; they cannot teach one to see
  and read from scratch as well as a pretrained model already does. Start from pretrained weights whenever
  a good starting point exists.
- **Memory decides what fits.** The AdamW optimiser keeps two extra numbers for every trained weight, so
  freezing most of a model, or training an adapter, is often what makes a fine-tune fit on a free 16&nbsp;GB
  GPU at all.
- **Frozen parts keep their knowledge, and their blind spots.** If the backbone is frozen, its handling of
  words is exactly as it was before fine-tuning; whether the trained part learned to use it is what a
  held-out test measures.

## Further reading

- Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021).
- Hugging Face's [PEFT documentation](https://huggingface.co/docs/peft), the library LeRobot uses for
  `--peft.*`.
- Used in [P6 · Language in the loop](../projects/p6_language_in_the_loop/index.md).
