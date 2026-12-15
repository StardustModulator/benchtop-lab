---
title: "P3 · 2. Train an MLP"
description: Train a behaviour-cloning MLP that predicts 30-step action chunks from joint state and object poses with LeRobot's lerobot-train on a CPU, and see why its falling loss says little about success.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 2 of 8
{ .eyebrow }

# Train an MLP

Your first policy is the simplest network that can work: a multilayer perceptron (MLP) that reads the 20
numbers of one frame and predicts the next second of joint targets. You train it with LeRobot's own
`lerobot-train`, the command you would use for any LeRobot policy.
{ .lead }

## The policy

A **multilayer perceptron** is a stack of fully connected layers with a non-linearity between them. Benchtop
Lab's `benchtop_mlp` policy (a LeRobot plugin) has three hidden layers of 256 units with ReLU activations,
about 183,000 weights in all. Its input is the normalised joint state (6 numbers) and object poses (14); its
output is an **action chunk**: the next 30 actions, one second at 30&nbsp;fps, which the robot plays before
the policy looks again. Chapter 5 explains why chunks help; for now, take 30 as the setting that measured
best.

It is trained by mean squared error between its normalised chunk and the expert's next 30 normalised actions,
exactly the regression of chapter 1.

## Train it

!!! info "The long run of this chapter"

    20,000 steps took 34&nbsp;minutes on the 8-core reference machine while other jobs kept it busy (load
    average, the number of processes running or waiting for a CPU, up to 16; [`baselines/training/mlp_p3.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/training/mlp_p3.json)).
    On a quiet machine expect it to be faster
    ([`baselines/training/`](https://github.com/StardustModulator/benchtop-lab/tree/main/baselines/training)
    has every timed run, with the machine's load). Start it, then read chapter 3 while it trains.

```bash
OMP_NUM_THREADS=2 uv run lerobot-train \
  --policy.type=benchtop_mlp --policy.discover_packages_path=benchtop_core.policies.mlp \
  --policy.hidden_dims='[256,256,256]' --policy.chunk_size=30 --policy.n_action_steps=30 \
  --policy.optimizer_lr=0.001 --policy.device=cpu --policy.push_to_hub=false \
  --dataset.repo_id=local/pick_place-noise-400 --dataset.root=outputs/demos-noise \
  --steps=20000 --batch_size=256 --num_workers=2 --save_freq=20000 --log_freq=1000 \
  --trackio.enable=false --output_dir=outputs/train/mlp --job_name=mlp
```

What the flags do:

- `--policy.type=benchtop_mlp` with `--policy.discover_packages_path=…` tells LeRobot where to find the
  plugin; every other `--policy.*` flag sets one field of its configuration.
- `--policy.chunk_size=30 --policy.n_action_steps=30`: predict 30 actions, play all 30.
- `--policy.push_to_hub=false`: keep the checkpoint on your machine; nothing is uploaded.
- `--dataset.repo_id` and `--dataset.root` point at your chapter 1 dataset; nothing is downloaded.
- `--steps=20000 --batch_size=256`: 5.1 million training samples, about 49 passes over the 104,548 frames.
  The seed is LeRobot's default, 1000: it fixes the initial weights and the order of the batches.
- `OMP_NUM_THREADS=2`: torch uses two threads. More threads do not make a network this small faster, and on
  a busy machine they make it slower (see [Common failures](common-failures.md#training-is-much-slower-than-the-estimate)).

The log opens with the dataset and the model, then prints one line per `log_freq` steps. These are the
reference run's lines (`baselines/training/mlp_p3.json`), trimmed to the step and the loss:

```text
INFO … ot_train.py:792 dataset.num_frames=104548 (105K)
INFO … ot_train.py:799 num_learnable_params=183220 (183K)
INFO … ot_train.py:894 step:1K … loss:0.040 …
INFO … ot_train.py:894 step:2K … loss:0.032 …
INFO … ot_train.py:894 step:4K … loss:0.025 …
INFO … ot_train.py:894 step:10K … loss:0.019 …
INFO … ot_train.py:894 step:20K … loss:0.015 …
INFO … ot_train.py:936 Checkpoint policy after step 20000
```

Each line's loss is the average since the previous line. The reference run logged every 100 steps, so its
`step:1K` line averages steps 901–1,000; yours, with `--log_freq=1000`, averages the first 1,000 steps,
including the steep start (0.255 after 100 steps), so it reads about 0.075. Averaged the same way, the
reference run's later lines would read 0.035, 0.026, 0.019 and 0.015: once the curve flattens, the window
hardly matters.

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p3-loss">
--8<-- "projects/p3_first_policy/lesson/figures/loss.svg"
</div>
<figcaption id="fig-p3-loss">The reference run's training loss, logged every 100 steps, on a logarithmic axis. Almost all of the fall happens in the first 1,000 steps; the remaining 19,000 take it from 0.040 to 0.015. Data: <code>baselines/training/mlp_p3.json</code>.</figcaption>
</figure>

The checkpoint is in `outputs/train/mlp/checkpoints/last/pretrained_model/`: the weights, the configuration
and the normalisation statistics of chapter 1, copied in.

## What the loss says, and what it does not

The loss is the mean squared error on *normalised* actions: 0.015 means a root-mean-square error of
about $\sqrt{0.015} \approx 0.12$ standard deviations: roughly 1.5–4° per arm joint and about 2 points of
the gripper's 0–100 scale (using the joints' spreads from chapter 1), averaged over the 30 steps of a chunk.

!!! question "Predict"

    The loss fell from 0.040 at step 1,000 to 0.015 at step 20,000 and was still creeping down. Write down two
    numbers: the success rate you expect on unseen seeds, and how much you expect it to improve if you
    trained twice as long.

Hold on to your prediction. Chapter 3 grades the policy, and chapter 4 explains the gap between the loss and
the grade. The short version: the loss is measured on the expert's frames, and the policy will spend its
episodes on its own.

??? example "Why not watch the loss on held-out demonstrations?"

    A validation loss, on demonstrations left out of training, would tell you whether the MLP generalises to
    new *start states* along the expert's path. It still would not tell you what happens after the policy's
    first mistake, which is off every demonstration's path. In behaviour cloning, the only reliable
    measurement of a policy is to run it.
