---
title: Training recipes
description: The CPU training recipes for P3's two reference policies, MLP behavior cloning and ACT from state, with the commands, the fixed seeds and the training times measured on an 8-core machine.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Reference · P3 baselines
{ .eyebrow }

# Training recipes

P3 trains two policies on a laptop-class CPU, with no GPU: a plain neural network that copies the expert one
step at a time, and ACT, which predicts a short plan of actions at once. This page gives the exact recipe for
each, the commands that run it, and how long it took on our 8-core build machine.
{ .lead }

Five terms carry this page:

- **Behavior cloning (BC)** trains a policy by supervised learning on demonstrations: given what the robot
  observed, predict the action the expert took.
- An **MLP** (multilayer perceptron) is the simplest neural network: a few fully connected layers.
- **ACT** (Action Chunking with Transformers) is LeRobot's transformer policy that predicts a **chunk**, the
  next *k* actions, from one observation (50 in `act_state`, 30 in `act_p3`; LeRobot's default is 100).
- A training **step** updates the weights once from a **batch** of samples drawn from the demonstrations.
- **Wall time** is how long training takes by the clock, start-up included; **CPU time** adds up every core's
  work, so it is larger than wall time when several cores help. The records measure wall time on the
  monotonic clock; their `calendar_minutes` is longer because it also counts the minutes our build sandbox
  was paused between jobs, when no training ran.

## The data

`mlp_bc` and `act_state` train on the same 100 demonstrations of [`pick_place`](tasks/pick_place.md), recorded
by the
scripted expert without cameras: each frame holds the six joint positions (`observation.state`), the cube and
box poses (`observation.environment_state`, 14 numbers) and the expert's action. P3 is state-based by design
(PLAN §5), so no image is decoded during training. P3's references, `mlp_p3` and `act_p3`, train on
400 demonstrations of the same task recorded with `benchtop demo --noise 1.0` (see below).

```bash
uv run python tools/train_baselines.py data    # benchtop demo pick_place --episodes 100 --cameras none
```

The recording takes about a minute and lands in `outputs/benchtop/baselines/data/pick_place-state-100`.

## The recipes

<!-- recipes:start -->
| Recipe | Policy | Steps × batch | Threads | Seed |
| --- | --- | ---: | ---: | ---: |
| `mlp_bc` | MLP behavior cloning (state + object poses) | 20,000 × 256 | 2 | 1000 |
| `act_state` | ACT from state + object poses (act_tiny, no images) | 20,000 × 8 | 4 | 1000 |
| `mlp_p3` | P3's MLP: 30-step chunks on noise-injected demonstrations | 20,000 × 256 | 2 | 1000 |
| `act_p3` | P3's ACT-state: 30-step chunks on noise-injected demonstrations | 8,000 × 32 | 1 | 1000 |

**`mlp_bc`.** 20k steps × batch 256 = 5.1M samples, about 200 passes over 100 demonstrations (~26k frames): a 140k-parameter MLP fits them long before that, so the run measures the policy, not under-training.

```text
--policy.type=benchtop_mlp
--policy.discover_packages_path=benchtop_core.policies.mlp
--policy.hidden_dims=[256,256,256]
--policy.chunk_size=1
--policy.n_action_steps=1
--policy.loss=mse
--policy.optimizer_lr=0.001
```

**`act_state`.** Spike B's act_tiny (ADR-022): 4.3M parameters, chunks of 50; 20k steps × batch 8 = 160k samples, about six passes over 100 demonstrations. Object poses are normalised like the state.

```text
--policy.type=act
--policy.dim_model=256
--policy.dim_feedforward=1024
--policy.n_encoder_layers=2
--policy.n_vae_encoder_layers=2
--policy.chunk_size=50
--policy.n_action_steps=50
--policy.normalization_mapping={"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ENV": "MEAN_STD", "ACTION": "MEAN_STD"}
```

**`mlp_p3`.** P3's CPU reference (ADR-048): `mlp_bc` predicting 30-step chunks, trained on 400 demonstrations recorded with `benchtop demo --noise 1.0`; 5.1M samples, about 49 passes over ~105k frames.

```text
--policy.type=benchtop_mlp
--policy.discover_packages_path=benchtop_core.policies.mlp
--policy.hidden_dims=[256,256,256]
--policy.chunk_size=30
--policy.n_action_steps=30
--policy.loss=mse
--policy.optimizer_lr=0.001
```

**`act_p3`.** `act_state`'s architecture with S38's tuned loop (ADR-048): lr 1e-4, 8k steps × batch 32 = 256k samples, chunks of 30 played in full, on the same 400 noise-injected demonstrations as `mlp_p3`. One thread: on a busy machine more threads stalled each step (S47: 1.3-1.6 s/step with 4, 0.2-0.35 with 1).

```text
--policy.type=act
--policy.dim_model=256
--policy.dim_feedforward=1024
--policy.n_encoder_layers=2
--policy.n_vae_encoder_layers=2
--policy.chunk_size=30
--policy.n_action_steps=30
--policy.optimizer_lr=0.0001
--policy.normalization_mapping={"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ENV": "MEAN_STD", "ACTION": "MEAN_STD"}
```
<!-- recipes:end -->

## Measured on the build machine

<!-- training-table:start -->
| Recipe | Steps × batch | Seconds per step | Wall time (min) | CPU time (min) | Final loss | Within 45 min |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `mlp_bc` | 20,000 × 256 | 0.015 | 5.4 | 14 | 0.001 | yes |
| `act_state` | 20,000 × 8 | 0.050 | 17.4 | 69 | 0.173 | yes |
| `mlp_p3` | 20,000 × 256 | 0.044 | 33.5 | 41 | 0.015 | yes |
| `act_p3` | 8,000 × 32 | 0.204 | 46.7 | 31 | 0.117 | **no** |
<!-- training-table:end -->

S37's two recipes fit P3's budget of 45 minutes on 8 cores with room to spare: the MLP in about 5 minutes, ACT in
about 17, while other build jobs kept the machine's load average between 4 and 8. P3's two recipes (S47) ran
while three other build lanes trained and graded on the same machine, at load averages of 13 to 34: `mlp_p3`
took 34 minutes, and `act_p3`, on one thread, 47 minutes of wall time for 31 minutes of CPU time, two minutes
over the budget. An earlier `act_p3` attempt with four threads at that load ran at 1.3 to 1.6 seconds a step,
four to six times slower than one thread (`observations` in
[`p3-lesson.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-lesson.json)).
Its CPU time suggests it fits the budget on a quieter machine; that has not been re-measured. Seconds per step is the median
of LeRobot's own timing after the first tenth of the run. The two final losses are not comparable: the MLP's is
the mean squared error of normalised actions, ACT's the L1 error of its chunks plus its VAE's KL term.

## What the trained policies do (so far)

Fitting the budget is not the same as solving the task. A practice grade of each checkpoint on 30 `val`
seeds of `pick_place` (`benchtop grade … --episodes 30`) gave **0 successes out of 30 for both**
(`baselines/training/sanity-check.json`):

- The **MLP** has learned the demonstrations (its final training loss is 0.001 in normalised units), yet on
  its own it never grasps the cube: 11 of the 30 episodes never even reached it. Each small error moves the arm to a state the demonstrations never visited,
  where the next prediction is worse. This *compounding error* is exactly what P3 asks you to observe, but a
  baseline at zero leaves nothing to compare.
- **ACT** gets further (14 episodes reached the grasp stage and 5 of them carried the cube), but its arm jitters
  (25 episodes), and its loss was still falling at the end (0.215 at step 10,000, 0.185 at 15,000, 0.172 at
  20,000): 20,000 steps of 8 samples is not enough for it to converge.

These recipes therefore fix *how long* P3's training takes; *how well* the policies do was S38's work, which
graded candidates on P3's 100 exam seeds (`baselines/calibration/p3-exam.json`, ADR-048). The best CPU policy is
this page's MLP loop with 30-step chunks (`--policy.chunk_size=30 --policy.n_action_steps=30`) trained on 400
demonstrations recorded with noise injected into the executed actions (`benchtop demo pick_place --cameras none
--episodes 400 --noise 1.0 --max-attempts 1000`, see [Record demonstrations](../guides/demonstrations.md)): **54 of 100**, against
19 of 100 on 400 clean demonstrations and 35 of 100 on 1,000. ACT-state on CPU reached 9 of 100 with actions
relative to the state (`benchtop_act`, `--policy.use_relative_actions=true` after recomputing relative action
statistics with `lerobot-edit-dataset --operation.type recompute_stats --operation.relative_action true --operation.chunk_size 30`).
P3's CPU Pass bar is set from these numbers; ACT-state's original bar moves to the GPU notebook path.

## Run them yourself

```bash
uv run python tools/train_baselines.py command mlp_bc   # print the full lerobot-train command
uv run python tools/train_baselines.py train mlp_bc     # train, time, write baselines/training/mlp_bc.json
uv run python tools/train_baselines.py train act_state
```

`mlp_p3` and `act_p3` train the same way (`train mlp_p3`, `train act_p3`), on P3's 400 noise-injected
demonstrations instead. Record them first, as P3's chapter 1 does:

```bash
cd projects/p3_first_policy && uv run benchtop demo pick_place --cameras none --episodes 400 --noise 1.0 \
  --max-attempts 1000 --out outputs/demos-noise --repo-id local/pick_place-noise-400
```

`train` runs LeRobot's own `lerobot-train` and writes the checkpoint to
`outputs/benchtop/baselines/<recipe>/run/checkpoints/last/pretrained_model`, which `benchtop grade` and
`lerobot-eval` load like any LeRobot checkpoint (`lerobot-eval` needs the plugin flag below for `mlp_bc`). Its
record in `baselines/training/<recipe>.json` keeps the command, the loss every 100 steps, the machine and its
load before and after.

## The MLP policy in LeRobot

The MLP is not one of LeRobot's built-in policies. Benchtop Lab ships it as a LeRobot "bring your own policy"
plugin, `benchtop_mlp`, in `benchtop_core.policies.mlp` ([API](api/benchtop_core.md#the-mlp-policy-plugin)).
Tell LeRobot's commands where it lives with one flag:

```bash
lerobot-train --policy.type=benchtop_mlp \
  --policy.discover_packages_path=benchtop_core.policies.mlp \
  --dataset.repo_id=local/pick_place-state-100 \
  --dataset.root=outputs/benchtop/baselines/data/pick_place-state-100 ...
lerobot-eval --policy.path=CHECKPOINT \
  --policy.discover_packages_path=benchtop_core.policies.mlp ...
```

`benchtop grade` needs no flag: it registers the plugin itself. Every hyperparameter is a flag, such as
`--policy.hidden_dims=[512,512]`, `--policy.chunk_size=10` (predict ten actions at once, as ACT does with its
chunks) or
`--policy.loss=l1`. The plugin reads state only: given a dataset with cameras it stops and says so, rather than
silently ignoring the images.

## Why the thread count is part of the recipe

PyTorch uses one thread per core by default. On a machine where anything else is busy (a browser, a test run,
another training job) every step then waits for the slowest core. On our build machine, with a load average of
about 5 from other work, ACT took 0.152 s per step with 8 threads and 0.047 s with 4: **3.2 times slower**
with every core in use. The small MLP gains nothing from more threads (0.013 s per step with 2, 0.015 s with 4).
Each recipe therefore sets `OMP_NUM_THREADS`: 2 for the MLP, 4 for ACT. If your machine is idle and has more
cores, more threads may help ACT a little; measure before you change it. The 400- and 600-step runs behind
these numbers are in `baselines/training/thread-check/`.

## Limits

- One machine: an 8-core Intel Xeon shared with other build jobs, Linux, PyTorch 2.15 (a CUDA build, run on
  the CPU), LeRobot 0.7.0.
  A laptop may be twice as fast or twice as slow; the record keeps the load so you can compare.
- The loss is not success. Success rates on held-out seeds were measured by grading these checkpoints in S38
  (`p3-exam.json`); P3's Pass bar is a lower bound of 0.30.
- Training is seeded (`--seed=1000`: weights, data order, the VAE's noise), but PyTorch does not promise
  bit-identical results across thread counts, machines or versions; expect the same loss curve to within a few
  percent, not to the last digit.
