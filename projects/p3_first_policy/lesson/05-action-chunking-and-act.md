---
title: "P3 · 5. Action chunking and ACT"
description: Why predicting a whole second of actions helps a behaviour-cloned policy, what ACT adds (a transformer, a CVAE and optional temporal ensembling), and how to train ACT from state and object poses on a CPU.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 5 of 8
{ .eyebrow }

# Action chunking and ACT

Your MLP already predicts 30 actions at a time. This chapter explains why that helps, then trains your second
policy, ACT, a transformer designed around action chunks.
{ .lead }

## Why chunks

An **action chunk** is a sequence of future actions predicted from one observation. Two settings control
it: `chunk_size`, how many actions the policy predicts, and `n_action_steps`, how many of them the robot
plays before the policy predicts again. The [action chunking primer](../../concepts/action-chunking.md)
covers both in detail; the short version:

- A 260-frame episode played in chunks of 30 takes 9 decisions instead of 260, so there are far fewer
  places where a small error can feed into the next input (chapter 4's compounding error).
- One prediction yields one coherent second of motion, so the arm does not alternate between two
  half-remembered demonstrations (the `jitter` failure).
- The cost: between decisions the policy is blind. If the cube slips, it notices up to 29 frames later.

!!! question "Predict"

    A calibration run took one MLP checkpoint (trained on 400 clean demonstrations) and played either all 30 actions of each chunk or only the first
    10 before predicting again. Looking three times as often sounds safer. Which version succeeded more often
    on 30 practice seeds?

??? example "Run (recorded) and explain"

    Playing all 30: **8 of 30**. Playing 10 of each 30: **2 of 30**, with 26 of the 28 failures in `jitter`
    ([`p3-tuning.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-tuning.json),
    runs `mlp_m3` and `mlp_m3_n10`, 400 clean demonstrations). A policy that has drifted off the
    demonstrations' path makes predictions that disagree with each other; re-planning more often switches
    between those disagreeing plans more often. Chunking helps exactly because it commits.

## ACT

**ACT** (Action Chunking with Transformers; Zhao et al., 2023) was designed for chunks:

- A **transformer encoder** reads the inputs (here: joint state and object poses; on a real robot also
  camera features), and a **decoder** produces all 30 actions of the chunk in one pass.
- During training a small **conditional variational autoencoder** (CVAE) encodes the expert's actual chunk
  into a latent "style" vector the decoder is also given. When demonstrations do the same thing in different
  ways, the latent tells them apart instead of the network averaging them. At test time the latent is zero.
- Optionally, **temporal ensembling** predicts a new chunk every frame and averages the overlapping
  predictions for the current frame. It is off here: on this task (in a calibration run of ACT on 100 clean demonstrations) it removed
  ACT's `jitter` but left the
  arm hesitating until time ran out, as often as re-planning every 10 frames did (see the primer's table).

ACT is LeRobot's own policy (`--policy.type=act`). The configuration below is a small one,
4.3 million weights (4,257,350) against the MLP's 183,000, that trains on a CPU.

## Train it

!!! info "The long run of this chapter"

    8,000 steps of 32 samples. The reference run took **47 minutes** on a shared 8-core machine under heavy load
    (31 minutes of CPU time, single thread; every hundredth step is logged in [`baselines/training/act_p3.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/training/act_p3.json)).

```bash
OMP_NUM_THREADS=1 uv run lerobot-train \
  --policy.type=act --policy.dim_model=256 --policy.dim_feedforward=1024 \
  --policy.n_encoder_layers=2 --policy.n_vae_encoder_layers=2 \
  --policy.chunk_size=30 --policy.n_action_steps=30 --policy.optimizer_lr=0.0001 \
  --policy.normalization_mapping='{"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ENV": "MEAN_STD", "ACTION": "MEAN_STD"}' \
  --policy.device=cpu --policy.push_to_hub=false \
  --dataset.repo_id=local/pick_place-noise-400 --dataset.root=outputs/demos-noise \
  --steps=8000 --batch_size=32 --num_workers=2 --save_freq=8000 --log_freq=100 \
  --trackio.enable=false --output_dir=outputs/train/act --job_name=act
```

Two flags deserve a closer look:

- `--policy.optimizer_lr=0.0001`: ten times LeRobot's ACT default (1e-5), which is meant for long GPU runs.
  8,000 steps is a short run, and P3's CPU recipes were tuned with 1e-4.
- `--policy.normalization_mapping=…ENV…`: LeRobot's ACT normalises `STATE`, `VISUAL` and `ACTION` features
  by default, but **not** `ENV`, the type of `observation.environment_state`. Without this flag the object
  poses reach the network raw (metres and quaternion components, next to normalised joints in units of
  standard deviations), the scale problem of the [normalisation primer](../../concepts/normalization.md).
  The MLP plugin normalises `ENV` by default.

The reference run's log (trimmed):

```text
INFO … ot_train.py:792 dataset.num_frames=104548 (105K)
INFO … ot_train.py:793 dataset.num_episodes=400
INFO … ot_train.py:799 num_learnable_params=4257350 (4M)
INFO … ot_train.py:894 step:500 … loss:0.260 …
INFO … ot_train.py:894 step:1K … loss:0.197 …
INFO … ot_train.py:894 step:4K … loss:0.137 …
INFO … ot_train.py:894 step:8K … loss:0.117 …
INFO … ot_train.py:936 Checkpoint policy after step 8000
```

Do not compare this loss with the MLP's 0.015. ACT's loss is a different quantity: the *absolute* error of
the chunk (L1, not squared) plus ten times the CVAE's KL term (the Kullback–Leibler divergence), which
measures how far the encoder's distribution of the latent "style" strays from a standard normal centred on
zero, the latent used at test time. Each policy's loss only says whether *that* run is still learning;
the exam compares them.

!!! question "Predict"

    ACT has 23 times as many weights as the MLP and an architecture built for chunks, but it sees each
    training frame fewer times (256,000 samples against 5.1 million). Will it beat the MLP on the exam?
    Write down your guess; chapter 6 measures it.
