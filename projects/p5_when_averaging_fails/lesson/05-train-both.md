---
title: "P5 · 5. Train both on a free GPU"
description: Train Diffusion Policy and ACT on the same 200 two-route demonstrations with the P5 notebook, bring both checkpoints home in one zip, the untimed CPU path from object poses, and your written predictions.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Chapter 5
{ .eyebrow }

# Train both on a free GPU

A comparison is fair when everything around the two policies is shared. Here Diffusion Policy and ACT learn
from the same 200 demonstrations, from the same cameras, with the same training seed, and are graded on the
same exam seeds; each keeps its own training recipe. This chapter trains both in one notebook session and
brings them back to grade.
{ .lead }

## Your predictions, first

The `predictions` reflection (Merit) must be written **before** you see any result of your own policies,
and the notebook prints a practice grade of Diffusion Policy as soon as it finishes training. So write them
now. In `reflections.md`, under the heading `## predictions`, write down, as numbers: each policy's exam
success; the share of each policy's successes that go left; the share of each policy's episodes that touch
the wall; and one sentence on why you expect ACT and Diffusion Policy to differ, or not, from
chapters&nbsp;2 to&nbsp;4. Chapter&nbsp;6 shows the whole file.

## The P5 notebook

`notebooks/p5_diffusion.ipynb`, at the root of the repository, runs the whole recipe top to bottom: both
policies, from the same demonstrations. The [GPU notebooks guide](../../guides/gpu-notebooks.md) walks through opening it: on Kaggle choose
*GPU T4 x2* and switch *Internet* on; on Colab choose the *T4 GPU* runtime; then *Run all*. Like P4's
notebook, it installs Benchtop Lab, picks the mixed precision your GPU supports (`fp16` on a T4) and runs
five commands (four with `COMPARE = False`, below) in its run folder, which it prints and keeps in the
Python variable `plan.root`
(`/kaggle/working/p5_diffusion` on Kaggle, `/content/p5_diffusion` on Colab). Written with `outputs/` for
that folder, they are:

```bash
# 1. Record 200 successful two-route demonstrations with both cameras (chapter 1)
benchtop demo obstacle_place --episodes 200 --cameras front,wrist --height 128 --width 128 --noise 1 \
  --max-attempts 600 --out outputs/data/recorded --repo-id local/p5_diffusion
# 2. Remove the object and wall poses, so the policy has to see them
lerobot-edit-dataset --repo_id=local/p5_diffusion --root=outputs/data/recorded \
  --new_repo_id=local/p5_diffusion-train --new_root=outputs/data/train \
  --operation.type=remove_feature "--operation.feature_names=['observation.environment_state']"
# 3. Train Diffusion Policy: 112-pixel random crops, DDIM with 10 denoising steps (chapter 4)
lerobot-train --policy.type=diffusion "--policy.crop_shape=[112,112]" \
  --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 \
  --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=local/p5_diffusion-train --dataset.root=outputs/data/train \
  --steps=50000 --batch_size=64 --num_workers=4 --seed=1000 \
  --output_dir=outputs/train --job_name=p5_diffusion
# 4. A practice grade of Diffusion Policy on 30 validation seeds (not the exam), from a rubric the notebook writes
benchtop grade outputs/practice-rubric.yaml --policy outputs/train/checkpoints/last/pretrained_model \
  --device cuda --out outputs/grade
# 5. Train ACT on the same training set (section 10): P4's recipe (50-action chunks, colour augmentation)
lerobot-train --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=local/p5_diffusion-train --dataset.root=outputs/data/train \
  --steps=40000 --batch_size=32 --num_workers=4 --seed=1000 \
  --output_dir=outputs/train-act --job_name=p5_act
```

The training commands are shortened here: the notebook adds the precision flag, logs every 100 steps and saves
only the last checkpoint (`--log_freq=100 --save_freq=<steps>`; LeRobot's own default logs every 200), and
turns off LeRobot's periodic evaluation and upload (`--env_eval_freq=0 --eval_steps=0`,
`--trackio.enable=false`), and prints the exact command before it runs it.

`--noise 1` adds one degree of random noise to the expert's commands while recording (the recorded actions
stay the expert's clean ones), so the demonstrations include small recoveries, as in P3. The two-route coin
of chapter&nbsp;1 is untouched, but a seed whose noisy episode fails is left out, so the 200 kept
demonstrations split close to half and half rather than exactly; the command prints the count of each route.
50,000 steps of 64 samples is 3.2&nbsp;million samples.

!!! warning "Time and memory on a T4 are estimates until measured"

    Diffusion Policy's recipe is sized for a 4-hour budget on one T4, and ACT's (P4's) for about 4 more,
    but no reference run has been timed on a T4 yet
    (ADR-051). If yours takes much longer, see
    [Common failures](common-failures.md#training-is-much-slower-than-4-hours). Kaggle gives about
    30&nbsp;GPU hours a week, enough for both policies and a retry.

## ACT on the same demonstrations

For the comparison (Distinction), ACT learns from the *same* training set as Diffusion Policy. The notebook
does this as its fifth command: with `COMPARE = True` in its first code cell (the default), its last section
(10) trains ACT with P4's recipe for ACT from two cameras (50-action chunks, an ImageNet-pretrained
ResNet-18, LeRobot's colour augmentation), the same seed and the same precision, into `train-act/` in the run
folder. It runs only after Diffusion Policy has been trained, practice-graded, recorded and packed, so an
ACT run that fails or is cut off costs you nothing already done.

The two trainings together are estimated at about 8&nbsp;hours on a T4, so run the notebook on Kaggle, and
not interactively: choose *Save Version → Save & Run All (Commit)*. A saved version runs for up to
12&nbsp;hours without your browser open and keeps everything under `/kaggle/working` in that version's
*Output* tab, while an interactive session can stop when it sits idle, and its files go with it. A free
Colab runtime usually disconnects long before both trainings finish, so on Colab, or if you aim for Pass or
Merit only, set `COMPARE = False` before running: those grades need `diffusion` alone. Distinction's ACT run
needs Kaggle, or the CPU path below.

Each policy keeps its own recipe (Diffusion Policy its random crops, ACT its colour augmentation), as a
practitioner would use them; what they share is the data, the cameras, the training seed and the exam. The
recipes also differ in length: Diffusion Policy sees 50,000&nbsp;×&nbsp;64 = 3.2&nbsp;million samples, ACT
40,000&nbsp;×&nbsp;32 = 1.28&nbsp;million. Mention that difference in your `collisions` reflection.

!!! question "Predict"

    Both runs log a `loss` every 100 steps. ACT's is the mean absolute error of its actions plus ten times the
    KL term; Diffusion Policy's is the squared error of the noise it predicts. Both are computed on
    normalised numbers (each joint's actions shifted and scaled by the dataset's statistics). Which will end lower? And does
    the answer tell you which policy will touch the wall less?

**Run.** Run the notebook, then read the last `loss` line of each training in its output (the logs are
also in the run folder's `logs/train.log` and `logs/train-act.log`).

**Explain.** The two losses measure different things on different scales (an error in normalised action units
plus a KL term, against an error in units of noise), so comparing them says nothing about which policy is better. Even
within one policy, a low training loss only says the policy imitates the demonstrations on frames it has
seen. For ACT on two-route data it can say less than that: a policy that drives into the wall every episode
can still have a modest loss, because on every frame where the routes agree it is right. The exam in
chapter&nbsp;6 is the only judge.

## Bring the checkpoints home

Each training leaves its policy in the folder `checkpoints/last/pretrained_model/` under its output folder:
a `config.json`, the weights in `model.safetensors`, and the normalisation statistics. The notebook packs
them into one file, `checkpoints.zip` in the run folder, with one folder per policy named as the rubric
names it: section&nbsp;9 writes it with Diffusion Policy, and section&nbsp;10 rewrites it with ACT added when
ACT has finished. It is large: Diffusion Policy alone has 278&nbsp;million parameters
([memory table](../../guides/gpu-notebooks.md)), over a gigabyte in fp32. Download it from the saved
version's *Output* tab (Kaggle) or the file browser (Colab) and unzip it into the project's `outputs/` folder;
from the project
folder, on any system:

```bash
uv run python -m zipfile -e checkpoints.zip outputs/
```

which gives:

```text
projects/p5_when_averaging_fails/outputs/
  diffusion/    config.json, model.safetensors, ... (train/checkpoints/last/pretrained_model/)
  act/          config.json, model.safetensors, ... (train-act/checkpoints/last/pretrained_model/)
```

They stay on your machine: the grader reads them locally, and nothing is uploaded anywhere.

## The CPU path: from object poses

Without a GPU you can still do this project, from the object poses instead of the cameras, as in P3. The
averaging problem is exactly the same: the coin is no more visible in the poses than in the pictures. The
rubric grants `environment_state` (the cube, wall and goal poses) as well as the cameras for this reason
(ADR-056), and grades both paths the same way. Record state-only demonstrations, and train each policy from
them on the CPU. LeRobot's default Diffusion Policy is large for a CPU; `policy_facts.py` (chapter&nbsp;4)
counts it for these inputs:

<!-- benchtop:output reference/policy-facts.txt -->
```text
Diffusion Policy from the joint state and object poses (chapter 5's CPU path)
  down_dims [512, 1024, 2048]   249.3 M parameters (the default)
  down_dims [128, 256, 512]      16.7 M parameters (smaller)
```

`down_dims` sets the number of channels at each level of the U-Net. The smaller setting has fifteen times
fewer parameters and is the one to start with on a CPU:

```bash
uv run benchtop demo obstacle_place --cameras none --episodes 200 --noise 1 --max-attempts 600 \
  --out outputs/data/state --repo-id local/p5_state
uv run lerobot-train --policy.type=diffusion "--policy.down_dims=[128,256,512]" \
  --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=10 --policy.device=cpu \
  --policy.push_to_hub=false --dataset.repo_id=local/p5_state --dataset.root=outputs/data/state \
  --steps=50000 --batch_size=64 --seed=1000 --output_dir=outputs/train-state --job_name=p5_diffusion_state
uv run lerobot-train --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --policy.device=cpu --policy.push_to_hub=false --dataset.repo_id=local/p5_state \
  --dataset.root=outputs/data/state --steps=40000 --batch_size=32 --seed=1000 \
  --output_dir=outputs/train-state-act --job_name=p5_act_state
```

Copy the two `pretrained_model/` folders to `outputs/diffusion/` and `outputs/act/` as above, and say in
your reflections that you took the CPU path. Both policies must take the same path: a Diffusion Policy from
the poses against an ACT from the cameras would compare inputs, not policies.

!!! warning "Measure first: the reference pair trained for 10,000 and 5,000 steps"

    The project's CPU reference pair was trained with these commands, with fewer steps: Diffusion Policy
    for 10,000 steps and ACT for 5,000, on the 8-core build machine with no GPU, shared with other jobs.
    Training both side by side took 4.1 hours of wall-clock time for Diffusion Policy and 6.2 hours for ACT,
    each stopped and resumed from its last saved checkpoint (`--resume=true`) along the way; at those rates
    the full 50,000 and 40,000 steps would have taken about a day and two days. The record of the run is
    `reference/cpu-baseline/run.json`. Your machine will differ, so run a short training first
    (`--steps=2000`) to measure its speed, then decide how many steps you can afford, and say in your
    reflections how many you trained.

**You keep:** `outputs/diffusion/` and `outputs/act/`, and your written predictions.
