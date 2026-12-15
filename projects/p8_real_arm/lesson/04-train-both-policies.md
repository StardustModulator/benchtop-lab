---
title: "P8 · 4. Train both policies"
description: Train one ACT recipe twice, on your real demonstrations and on the sim twin's, on a free GPU; then grade the twin's policy on P4's exam seeds so you have a simulated number to set against the real one.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Chapter 4
{ .eyebrow }

# Train both policies

You now have two datasets of the same task, recorded by the same hands: one on your bench, one in the
simulator. Train the same recipe on each. Then the only thing that differs between the two policies is the
world their data came from, and the gap between their results is something you can reason about.
{ .lead }

## The recipe

The policy is **ACT** (Action Chunking with Transformers), the one you trained from cameras in P4: a ResNet-18
reads each camera image, a transformer combines the images with the joint state, and the network predicts the
next 50 joint targets at once (an *action chunk*), which the arm then plays at 30&nbsp;fps. P8 keeps P4's
policy settings (50-step chunks, LeRobot's colour and sharpness augmentation) and uses LeRobot's own batch size
and step count, the setting its real-robot guide trains with:

| Setting | Flag | Why |
| --- | --- | --- |
| Policy | `--policy.type=act` | P4's policy, introduced on low-cost arms like yours |
| Chunk | `--policy.chunk_size=50 --policy.n_action_steps=50` | 1.7&nbsp;s of motion per prediction, as in P4 |
| Augmentation | `--dataset.image_transforms.enable=true` | Up to three of LeRobot's six random changes per image: brightness, contrast, saturation, hue, sharpness, and a small shift and turn (±5%, ±5°), so the policy does not rely on one exact lighting or camera position |
| Batch × steps | `--batch_size=8 --steps=100000` | LeRobot's defaults: 640 × 480 images take about 19 times the memory of P4's 128 × 128 per sample, so P4's batch of 32 may not fit a T4 |

Both policies use exactly these settings. The twin's images are 128 × 128 and the real ones 640 × 480; that
difference is part of what you compare (it is already on your difference list from chapter 2).

## Train on a free GPU

**Needs a GPU**, and not run while writing this lesson: about 4&nbsp;hours per policy on a T4 (the free
NVIDIA GPU of Kaggle and Colab) is an estimate, *provisional*, not measured on a real dataset. The [free cloud GPUs guide](../../guides/gpu-notebooks.md#before-you-start) explains Kaggle and
Colab. Open the P4 notebook there and run only its install and GPU-check steps; then zip your dataset folder,
upload it to the notebook, unzip it into `outputs/real-dataset`, and run the command in a new cell that
starts with the line `%%bash` (a notebook cell is Python unless told otherwise):

```bash
lerobot-train \
  --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --dataset.image_transforms.enable=true \
  --dataset.repo_id=local/p8-real --dataset.root=outputs/real-dataset \
  --batch_size=8 --steps=100000 \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/train/real-act
```

Do the same for the twin, changing only the dataset and the output folder:
`--dataset.repo_id=local/p8-sim-twin --dataset.root=outputs/sim-twin-dataset --output_dir=outputs/train/sim-act`.
Download each `checkpoints/last/pretrained_model/` folder into the same place in your project folder. If a
run stops with *CUDA out of memory*, halve `--batch_size` and double `--steps` for **both** policies.

A free session can end before a run does (Colab disconnects idle or long sessions). `lerobot-train` saves a
checkpoint every 20,000 steps by default; to resume from the last one, run
`lerobot-train --config_path=outputs/train/real-act/checkpoints/last/pretrained_model/train_config.json --resume=true`.
A session's disk is wiped when it ends, so keep `outputs/train/` somewhere that survives: on Colab, a folder
in
your Google Drive; on Kaggle, run the notebook as a saved version, whose output folder is kept.

The dataset is yours: uploading it to a private notebook session is your choice. Nothing in these commands
publishes it (`--policy.push_to_hub=false`, and no `--dataset.push_to_hub`).

## Grade the twin in simulation

The twin's policy can be graded on held-out exam seeds, which no real policy can. Use P4's rubric, whose
`act_vision` policy observes exactly what yours does (the joint state, `front` and `wrist` at 128 × 128), and
its `nominal` suite: 100 exam seeds of `pick_place` with no perturbation.

!!! question "Predict"

    Before you grade your own policy, try the command on the scripted expert (it always knows where the
    cube is) on only 10 seeds. If it succeeds every time, what is the lower bound of its 95% interval, and
    does that clear P4's Pass bar of 0.60? What would the same 10 of 10 tell you about a policy?

**Run.**

```bash
uv run benchtop grade ../p4_seeing_is_believing --policy act_vision=expert --suites nominal --episodes 10 \
  --no-videos --out outputs/sim-grade-practice
```

The rows of the report that matter here:

```text
--8<-- "projects/p8_real_arm/reference/sim-grade-practice.txt"
```

**Explain.** Ten of ten gives a lower bound of 72%: it clears 0.60, but only just. A single failure would
already fail it: 9 of 10 has a lower bound of 59.6%. This is why P4's exam runs 100 seeds and P8's real evaluation runs
20 trials, and why both are judged on the lower bound. The run says *practice run, not official* because
it ran only part of P4's exam (`--suites`, `--episodes`); your twin's run below says so too, since it runs one
suite of four, and that is all P8 needs from it. The other criteria are not met because they belong to P4's
own hand-in.

Now grade your twin's policy on the full suite of 100 seeds (drop `--episodes`). The ten practice episodes
above took 5½&nbsp;minutes on three CPU workers while writing this lesson (the S61 entry of the project's
progress log), and a trained ACT is slower per step than the scripted expert, so expect an hour or more on a
laptop CPU (*provisional*); add `--device cuda` on a GPU machine to speed up the policy's part. This command
was not run here, because no twin policy exists yet:

```bash
uv run benchtop grade ../p4_seeing_is_believing --policy act_vision=outputs/train/sim-act/checkpoints/last/pretrained_model \
  --suites nominal --out outputs/sim-grade
```

Write down its success rate and interval from `outputs/sim-grade/report.md` next to your prediction for the
real arm. You need both in chapter 6.

## You keep

- `outputs/train/real-act/` and `outputs/train/sim-act/`: one recipe, two datasets.
- `outputs/sim-grade/results.json` and its report: the twin's policy on 100 exam seeds, with its interval.
- A written prediction of the real success rate, made before you run a single real trial.
