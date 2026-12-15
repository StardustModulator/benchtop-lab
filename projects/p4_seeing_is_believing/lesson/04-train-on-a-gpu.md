---
title: "P4 · 4. Train on a free GPU"
description: Train ACT from two cameras and the joint state on a free Kaggle or Colab T4 with the P4 notebook, check the GPU is busy, train the front-only ablation on the same data without the wrist camera, and bring both checkpoints home.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Chapter 4
{ .eyebrow }

# Train on a free GPU

ACT from images is the first policy in this course that a laptop cannot train in an afternoon. This chapter
runs it on a free notebook GPU, trains a second policy without the wrist camera for the ablation, and brings
both back to grade.
{ .lead }

## The P4 notebook

`notebooks/p4_act_vision.ipynb`, at the root of the repository, runs the whole recipe top to bottom. The
[GPU notebooks guide](../../guides/gpu-notebooks.md) walks through opening it: on Kaggle choose *GPU T4 x2*
and switch *Internet* on; on Colab choose the *T4 GPU* runtime; then *Run all*. The notebook installs
Benchtop Lab, picks the mixed precision your GPU supports (`fp16` on a T4, which has no fast `bf16`) and runs
four commands in its run folder, which it prints and keeps in the Python variable `plan.root`
(`/kaggle/working/p4_act_vision` on Kaggle, `/content/p4_act_vision` on Colab). Written with `outputs/` for
that folder, they are:

```bash
# 1. Record 200 successful demonstrations with both cameras (the expert of chapter 1)
benchtop demo pick_place --episodes 200 --cameras front,wrist --height 128 --width 128 --noise 1 \
  --max-attempts 600 --out outputs/data/recorded --repo-id local/p4_act_vision
# 2. Remove the object poses (chapter 1)
lerobot-edit-dataset --repo_id=local/p4_act_vision --root=outputs/data/recorded \
  --new_repo_id=local/p4_act_vision-train --new_root=outputs/data/train \
  --operation.type=remove_feature "--operation.feature_names=['observation.environment_state']"
# 3. Train ACT: 50-action chunks, ImageNet-pretrained ResNet-18, augmentation on (chapters 2 and 3)
lerobot-train --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=local/p4_act_vision-train --dataset.root=outputs/data/train \
  --steps=40000 --batch_size=32 --num_workers=4 --seed=1000 \
  --output_dir=outputs/train --job_name=p4_act_vision
# 4. A practice grade on 30 validation seeds (not the exam), from a rubric the notebook writes
benchtop grade outputs/practice-rubric.yaml --policy outputs/train/checkpoints/last/pretrained_model \
  --device cuda --out outputs/grade
```

The training command is shortened here: the notebook adds the precision flag and turns off LeRobot's
periodic evaluation and upload (`--env_eval_freq=0 --eval_steps=0`, `--trackio.enable=false`), sets the
logging and saving intervals (`--log_freq=100 --save_freq=40000`), and prints the exact command before it
runs it.

40,000 steps of 32 samples is 1.3&nbsp;million frames, about 25 passes over the 52,000 frames of 200
demonstrations. Our memory estimate for this run on a T4 is 3.9&nbsp;GiB of its 16, measured on a CPU and
scaled (`baselines/gpu/memory.json`), so there is room for a larger batch if you want one.

!!! warning "Time and memory on a T4 are estimates until measured"

    The recipe is sized for a 4-hour budget on one T4, but no reference run has been timed on a T4 yet
    (ADR-051). If yours takes much longer, see [Common failures](common-failures.md#training-is-much-slower-than-4-hours).
    Kaggle gives about 30&nbsp;GPU hours a week, enough for both policies and a retry. So far the recipe
    has run only at dry-run size (two training steps per policy); the loss, time and memory of a full run
    are unmeasured (ADR-067).

## Is the GPU busy?

Every 100 steps LeRobot logs a line with, among others, `updt_s` (the mean time of one update on the GPU over those 100 steps, in
seconds) and `data_s` (the mean wait for a batch). If `data_s` is a large part of `updt_s + data_s`, the
GPU is waiting for the CPU to decode video and augment frames. Add
`--dataset.image_transforms.backend=gpu` to move the augmentation onto the GPU (chapter&nbsp;3), and, on
Colab's 2 cores, try `--num_workers=2`.

## The ablation: the same recipe without the wrist camera

An **ablation** removes one part of a system and measures what changes, so that you learn what that part
contributed. Here the part is the wrist camera. Everything else must stay the same, or the comparison means
nothing: same demonstrations, same flags, same seed, same steps. So you remove the wrist stream from the
training set you already have and train again:

!!! question "Predict"

    The front-only policy has 16 fewer tokens to attend to but the same transformer. Will its training loss
    end higher or lower than `act_vision`'s? And does a lower training loss mean a higher exam success (think
    back to P3)?

**Run.** First, on your own machine, see what removing the wrist stream does to the small dataset of
chapter&nbsp;1:

```bash
uv run lerobot-edit-dataset --repo_id=local/p4_act_vision-train --root=outputs/train-set \
  --new_repo_id=local/p4_act_vision-front --new_root=outputs/front-set \
  --operation.type=remove_feature "--operation.feature_names=['observation.images.wrist']"
```

<!-- benchtop:output reference/strip-wrist.txt -->
```text
INFO ... Removing features ['observation.images.wrist'] from local/p4_act_vision-train
INFO ... Recalculating dataset statistics...
INFO ... Dataset saved to ...
INFO ... Remaining features: ['observation.state', 'observation.images.front', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
```

The notebook does the same on the full training set in its section&nbsp;10, after `act_vision` has been
trained, graded and packed, and then trains again with the same recipe, changing only the dataset, the
output folder and the job name. Written with `outputs/` for the run folder, its two commands are:

```bash
# 5. Remove the wrist camera from the training set
lerobot-edit-dataset --repo_id=local/p4_act_vision-train --root=outputs/data/train \
  --new_repo_id=local/p4_act_vision-act_front_only --new_root=outputs/data/act_front_only \
  --operation.type=remove_feature "--operation.feature_names=['observation.images.wrist']"
# 6. Train the same recipe on it
lerobot-train --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=local/p4_act_vision-act_front_only --dataset.root=outputs/data/act_front_only \
  --accelerator.mixed_precision=fp16 --steps=40000 --batch_size=32 --num_workers=4 --log_freq=100 \
  --save_freq=40000 --env_eval_freq=0 --eval_steps=0 --trackio.enable=false --seed=1000 \
  --output_dir=outputs/train-act_front_only --job_name=p4_act_front_only
```

If you aim for Pass or Merit only, set `COMPARE = False` in the notebook's first code cell to skip this second
run: those grades need `act_vision` alone. On Colab, whose free runtimes rarely last 8&nbsp;hours, that is the
safer choice.

**Explain.** Compare the last logged `loss` of the two runs. Whichever is lower, do not read it as a
verdict: training loss measures how well each policy imitates the expert on frames it has seen, not whether
it can finish the task on a new seed. A front-only policy can fit its demonstrations well and still miss the
cube by a centimetre in closed loop (each action changes the next image the policy sees), where small errors compound (P3). The exam in chapter&nbsp;6 is the only
judge.

## While it trains: one frame by hand

Training takes hours, and every step of it repeats five small operations on each camera frame that LeRobot
and torchvision do out of sight. `starter/see_by_hand.py` asks you to write them yourself in numpy, one TODO
each: turn the uint8 frame into floats from 0 to 1 with colour first; normalise each channel with ImageNet's
numbers (chapter&nbsp;2); count the positions of ResNet-18's shrinking layers to find its feature grid
(chapter&nbsp;2's 16 tokens); change the contrast as the augmentation does (chapter&nbsp;3); and measure how
many pixels a change visibly moves, a measure you will meet again in chapter&nbsp;5. Fill in the TODOs in order;
each is one to four lines, and until one is done the program stops there and prints its hint. Check your
functions without rendering anything:

```bash
P4_CHECK=starter uv run pytest tests/test_p4_see.py -q
```

!!! question "Predict"

    LeRobot's augmentation changes contrast by up to 20&nbsp;% either way. What share of the front image's
    pixels do you think a 20&nbsp;% contrast change visibly moves (any channel by more than 32 of 255
    levels)? And a lighting change at severity&nbsp;2, the middle of the exam's three strengths?

**Run.** From the project folder (put `MUJOCO_GL=egl` in front on a machine without a display), once every
TODO passes:

```bash
uv run python starter/see_by_hand.py
```

<!-- benchtop:output reference/see-by-hand.txt -->
```text
seed 0, front camera, 128 x 128 pixels
step 1  to_unit    (128, 128, 3) uint8 -> (3, 128, 128) float32, 0.000 to 0.953
step 2  normalise  channel means red +0.29, green +0.34, blue +0.33
                   channel spreads red 0.72, green 0.66, blue 0.71
step 3  ResNet-18  128 -> 64 -> 32 -> 16 -> 8 -> 4: a 4 x 4 grid = 16 tokens per camera
                   (96 px -> 9, 224 px -> 49 tokens)
step 4  contrast x0.8  mean change  6.7 levels, visibly changed   0.0 %
step 4  contrast x1.2  mean change  6.3 levels, visibly changed   0.0 %
step 5  lighting:2     mean change 41.0 levels, visibly changed  90.3 %
```

**Explain.** After ImageNet's normalisation the channels sit near zero with spreads below one: the range the
pretrained filters were trained on. One frame is not ImageNet's average, so they are not exactly 0 and 1. The
grid shrinks 128 pixels to 4 in five halvings, so each of the 16 tokens stands for a 32-pixel block. A
contrast change of 20&nbsp;% moves the frame by under 7 levels with no pixel visibly changed: the blend moves
each channel by a fifth of its distance from the mean grey, so to move more than 32 levels a channel would
have to lie more than 160 levels from grey. That is one transform of three that augmentation draws per frame;
with brightness, hue, sharpness and the affine shift, chapter&nbsp;3 measured the whole augmentation at 15.8
levels and 13.6&nbsp;% of front pixels visibly changed. The lighting change at severity&nbsp;2 (the middle of
the exam's three strengths, chapter&nbsp;5) visibly moves 90.3&nbsp;% of this one frame; chapter&nbsp;5 averages
20 episodes (91.1&nbsp;%). Augmentation covers lighting only partly, and chapter&nbsp;5 shows why pixel distance
alone does not predict what a perturbation costs. The reference solution is `solution/see_by_hand.py`.

## Bring the checkpoints home

The notebook packs both trained policies into `checkpoints.zip` in its run folder, one folder per policy,
named as the rubric names them: each is LeRobot's `pretrained_model/` (a `config.json`, the weights in
`model.safetensors` and the normalisation statistics). Download the zip (on Kaggle, from the notebook's
*Output* panel; on Colab, from the file browser) and, from the project folder, unzip it into `outputs/`:

```bash
unzip checkpoints.zip -d outputs/
```

```text
outputs/
  act_vision/        ← {plan.root}/train/checkpoints/last/pretrained_model/
  act_front_only/    ← {plan.root}/train-act_front_only/checkpoints/last/pretrained_model/
```

The two must be different checkpoints, and `act_front_only` must be the one trained without the wrist
camera: the grader checks that both ran the same seeds, that their weights differ (it records each
checkpoint's hash) and that `act_front_only` declares no `observation.images.wrist` input. If any of these
fails, the `wrist_ablation` criterion is not met and the report card says which.

They stay on your machine: the grader reads them locally, and nothing is uploaded anywhere.

!!! note "The CPU path"

    Every command above also runs with `--policy.device=cpu`, and the notebook has a CPU dry-run mode that
    trains for a handful of steps to check the pipeline end to end. We have not timed a full 40,000-step run on
    a CPU: expect it to take many times longer than on a T4, and use the CPU only to check that your commands
    work.

## You keep

`outputs/act_vision/` and `outputs/act_front_only/`, and the last training loss of each, to set beside
their exam results when you write the `ablation` reflection.
