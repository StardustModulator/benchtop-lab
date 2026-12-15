---
title: "P6 · 4. Fine-tune, don't start from scratch"
description: Why 200 demonstrations are enough to fine-tune a pretrained VLA but not to teach a policy language from nothing, what LeRobot's SmolVLA recipe freezes and trains, and what a LoRA adapter is and costs, with LeRobot 0.7's peft flags.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Chapter 4
{ .eyebrow }

# Fine-tune, don't start from scratch

Two hundred demonstrations cannot teach a network what a word is. They can teach a network that already
knows to point that knowledge at the arm. This chapter is about deciding which weights to change.
{ .lead }

## Three ways to train

**From scratch** means every weight starts random. A policy trained this way on chapter&nbsp;2's data sees
16 sentences and 12 words besides the colours. It might well learn that the token for "blue" goes with the
blue cube, but nothing else: "block" or "tray" would be tokens it never trained on, with embeddings no better
than random. And it would have to learn to see from 200 demonstrations, with at most an ImageNet image
encoder to start from, as ACT in P4.

**Full fine-tuning** starts from pretrained weights, here `lerobot/smolvla_base`, and updates all of them
on your data. The backbone already knows images and words; `smolvla_base` was also pretrained to produce
actions, on community datasets recorded with low-cost arms like yours. But updating 450&nbsp;million
weights on 200 demonstrations risks *catastrophic forgetting*: the backbone drifts towards the 16 sentences
and loses some of what it knew about the rest of the language. It is also costly: the AdamW optimiser keeps
two extra numbers for every trained weight.

**Partial fine-tuning** freezes most of the model and trains a small part. That is LeRobot's default for
SmolVLA, the `trained` line of chapter&nbsp;3:

| Setting | Default | What it does |
| --- | --- | --- |
| `--policy.freeze_vision_encoder` | `true` | the vision encoder keeps its pretrained weights |
| `--policy.train_expert_only` | `true` | the whole backbone, language model included, is frozen; the action expert trains |
| `--policy.train_state_proj` | `true` | the layer that turns the joint state into a token trains too |

A CPU measurement of the recipe's model, recorded in `baselines/gpu/memory.json`, counted: **99,880,992 of
its 450,046,176 parameters train, 22&nbsp;%**. So in the P6 recipe the backbone's understanding of words and
images does not change at all. What learns is the action expert: how to read the backbone's features for
*this* arm, *these* cameras and *this* task. The paraphrases test whether the expert learned to read the
colour in those features, or the whole sentence.

## LoRA: a small change to a big matrix

There is a fourth way, between freezing a layer and training it fully. Most of a transformer's weights sit
in large matrices: a layer computes `y = W x` with `W` of size *d*&nbsp;×&nbsp;*k*. **LoRA** (low-rank
adaptation, Hu et al., 2021) freezes `W` and learns a correction made of two thin matrices, `B` of size
*d*&nbsp;×&nbsp;*r* and `A` of size *r*&nbsp;×&nbsp;*k*:

```text
y = W x + (α / r) · B A x
```

The **rank** *r* is small, typically 4 to 64, so `B A` can only change `W` in *r* directions. `B` starts at
zero, so training begins from exactly the pretrained model; `α` (`lora_alpha`) scales the correction.
After training, `B A` can be added into `W` once (*merged*), and the model runs as fast as before.

!!! question "Predict"

    A 1,000&nbsp;×&nbsp;1,000 matrix has a million weights. With rank *r*&nbsp;=&nbsp;16, how many weights
    does its LoRA adapter train, as a share of the million? What happens to that share when you double
    *r*?

**Run.** The second half of `smolvla_parts.py`'s output does the arithmetic with LeRobot's own `PeftConfig`
defaults:

```bash
uv run python smolvla_parts.py
```

<!-- benchtop:output reference/smolvla-parts.txt -->
```text
SmolVLA in LeRobot 0.7.0 (SmolVLAConfig defaults; nothing downloaded)
⋮
LoRA through --peft.* (PeftConfig defaults: method LORA, rank r = 16)
  1,000 × 1,000 matrix    1,000,000 parameters to fine-tune in full (an example size)
  LoRA, r = 4                 8,000 = 4 × (1,000 + 1,000), 0.8% of it
  LoRA, r = 16               32,000 = 16 × (1,000 + 1,000), 3.2% of it
  LoRA, r = 64              128,000 = 64 × (1,000 + 1,000), 12.8% of it
```

**Explain.** An adapter trains *r*&nbsp;×&nbsp;(*d*&nbsp;+&nbsp;*k*) weights instead of
*d*&nbsp;×&nbsp;*k*: 3.2&nbsp;% of the matrix at LeRobot's default rank of 16. The share grows linearly with
*r* and shrinks as matrices get larger, because *d*&nbsp;×&nbsp;*k* grows faster than *d*&nbsp;+&nbsp;*k*.
Fewer trained weights mean less optimiser memory, a smaller file to keep, and less room to forget: the
frozen `W` is still there underneath.

## LoRA by hand

Counting weights says what an adapter costs. What it can *learn* is easier to see on one layer you build
yourself. `starter/lora_by_hand.py` freezes a 256&nbsp;×&nbsp;192 "pretrained" matrix `W` and sets a task
that needs `W` to change by a matrix `ΔW` of **rank 8**: the change moves the layer's outputs in 8
directions, by amounts (its *singular values*) from 3 down to 0.1. It then trains adapters of rank 1, 2, 4,
8 and 16 by plain gradient descent, written out in numpy, and prints how much of `ΔW` each one still misses.
Fill in its four TODOs first, each one to three lines of numpy: count an adapter's weights, start one with
`B` at zero, merge it into `W`, and compute the adapted layer's outputs. Until a TODO is done the program
stops there with a hint. Check your answers with

```bash
P6_CHECK=starter uv run pytest tests/test_p6_lora.py -q
```

!!! question "Predict"

    Before training, every adapter misses all of the change. The rank-4 adapter has room for 4 of the
    change's 8 directions. After 5,000 steps, what share of the change will it still miss? (Hint: the
    missing share is measured like a length, so square the singular values before you add them.) And how
    much will rank 16, with twice the directions the change needs, miss?

**Run.** From the project folder:

```bash
uv run python starter/lora_by_hand.py
```

<!-- benchtop:output reference/lora-by-hand.txt -->
```text
⋮
rank    trained   share  missing before     after    best
   1        448    0.9%           1.000     0.647   0.647
   2        896    1.8%           1.000     0.400   0.400
   4      1,792    3.6%           1.000     0.159   0.159
   8      3,584    7.3%           1.000     0.000   0.000
  16      7,168   14.6%           1.000     0.000   0.000

merged W + (alpha/r)·B A gives the adapter's outputs on 64 random inputs: yes
```

**Explain.** Every adapter starts by missing the whole change (1.000), because `B` starts at zero: step 0 is
exactly the pretrained layer. A rank-*r* adapter can change the layer in at most *r* directions, and its
best choice is the change's *r* largest. The `best` column is what the other directions hold (the
Eckart–Young theorem): no rank-*r* adapter can miss less, and here training reaches that floor. Rank 4 keeps
missing 0.159 = √[(0.5² + 0.3² + 0.2² + 0.1²) / (3² + 2² + … + 0.1²)], the four directions it has no room
for, however long it trains. From rank 8 on, the adapter can represent the whole change, and rank 16 does no
better than 8, at twice the weights. So a rank that is too small does not make fine-tuning slower: in this
layer it makes part of the change impossible. In SmolVLA you cannot see the rank of the change a task needs,
which is why LoRA ranks are chosen by trying a few. The last line is the reason merging is free:
`W + (α/r)·B A` computes the same outputs as the adapter.

Try `--steps 300`: training learns the large directions first and the smallest (0.1) last, so rank 8 is not
yet at its floor.

## LoRA in LeRobot 0.7

`lerobot-train` wraps a policy in a LoRA adapter when you pass any `--peft.*` flag; it needs LeRobot's
`peft` extra (`uv pip install 'lerobot[peft]>=0.7,<0.8'`; `uv sync` removes it again). The flags are
those of `PeftConfig`:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--peft.method_type` | `LORA` | the adapter method |
| `--peft.r` | `16` | the rank |
| `--peft.lora_alpha` | unset (the PEFT library's 8) | the scale α; `r` or `2r` are common choices |
| `--peft.target_modules` | the policy's own default | which layers get an adapter (a name, a list or a regular expression) |
| `--peft.full_training_modules` | the policy's own default (none for SmolVLA) | layers trained in full beside the adapters |

For SmolVLA, LeRobot&nbsp;0.7.0's default targets are the last thing `smolvla_parts.py` prints:

<!-- benchtop:output reference/smolvla-parts.txt -->
```text
⋮
LoRA targets when --peft.target_modules is unset (SmolVLA's default, a regular expression)
  (model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj|model\.(state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out))
  trained in full beside them: nothing
```

Read the expression as two alternatives. The first matches the query and value projections (`q_proj`,
`v_proj`) of every attention layer inside `lm_expert`, the action expert. The second matches the small
layers that project the state, the actions and the flow-matching time step. Everything else stays frozen,
the expert's other attention projections and its feed-forward layers included: a much smaller change than the
recipe's full training of the expert.

With the recipe's `--policy.load_vlm_weights=false`, adding a `--peft.*` flag makes LeRobot log *"Training
SmolVLA from scratch using PEFT. This is unlikely to yield good results."* Here that warning is misleading:
`--policy.path=lerobot/smolvla_base` still loads every pretrained weight (chapter&nbsp;5). We have not run a
LoRA fine-tune of SmolVLA ourselves.

!!! warning "The P6 recipe trains without LoRA, and the grader needs a full checkpoint"

    The recipe in chapter&nbsp;5 is the partial fine-tune above: it already fits a T4, so LoRA is an
    experiment here, not a requirement. If you try it, keep the checkpoint you hand in a full one: Benchtop
    Lab cannot yet grade a LoRA adapter on its own and stops with a message saying so ([Common
    failures](common-failures.md#the-grader-says-the-checkpoint-is-a-peft-adapter)). LoRA becomes
    interesting when you *do* want to adapt the frozen backbone, for example its language layers, cheaply:
    one of the ideas you might propose in the `paraphrases` reflection.

## You keep

The LoRA arithmetic, and a clear picture of which of SmolVLA's weights your fine-tune changes: the action
expert and the state projection, not the parts that read words and images. The `architecture` reflection
(Merit, chapter&nbsp;6) asks you to explain exactly this, for your own fine-tune.
