---
title: "P4 · 3. Augmentation"
description: What LeRobot 0.7's image augmentation does to a training frame (colour jitter, sharpness and a small affine shift), how to look at it with lerobot-imgtransform-viz, where it runs (dataloader or batched on the GPU), and which test-time changes it can and cannot prepare a policy for.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Chapter 3
{ .eyebrow }

# Augmentation

Two hundred demonstrations recorded under one light, from one camera position, show the policy a very narrow
slice of what the world can look like. Augmentation widens that slice for free, by changing the training
images in ways that should not change the action.
{ .lead }

## What augmentation is

**Data augmentation** applies random, label-preserving changes to each training example every time it is
used: here, a slightly brighter or bluer or shifted copy of a camera frame, paired with the *same* action the
expert took. The policy sees each frame in many variants and so has to rely on what stays constant across
them, the cube and the gripper, rather than on, say, the exact shade of the table.

LeRobot 0.7 turns it on with one flag, `--dataset.image_transforms.enable=true`, which the P4 recipe sets.
Its defaults are six transforms, of which each frame of each camera draws **exactly three** (without
replacement, in a fixed order):

| Transform | Default range | Mimics |
| --- | --- | --- |
| brightness | ×0.8–1.2 | a dimmer or brighter room |
| contrast | ×0.8–1.2 | haze, a flatter or harsher light |
| saturation | ×0.5–1.5 | a greyer or more vivid camera |
| hue | ±0.05 of the colour wheel | a warmer or cooler light |
| sharpness | ×0.5–1.5 | focus and motion blur |
| affine | rotate ±5°, shift ±5&nbsp;% | a camera mounted slightly differently |

## Look at it

!!! question "Predict"

    Picture the front image of chapter&nbsp;1 after three of the six transforms. Will the cube still be
    recognisable in every variant? Which transform do you expect to change the image most visibly?

**Run.** LeRobot ships a viewer that writes examples of each transform, and of the combination, as images.
It looks datasets up under `HF_LEROBOT_HOME` rather than taking `--root`, so point that at a folder holding
your dataset under its repository id first:

```bash
mkdir -p outputs/lerobot-home/local
ln -sfn "$PWD/outputs/train-set" outputs/lerobot-home/local/p4_act_vision-train
HF_LEROBOT_HOME="$PWD/outputs/lerobot-home" uv run lerobot-imgtransform-viz \
  --repo_id=local/p4_act_vision-train --image_transforms.enable=true
```

<!-- benchtop:output reference/imgtransform-viz.txt -->
```text
Original frame saved to:
    outputs/image_transforms/p4_act_vision-train/original_frame.png.
Combined transforms examples saved to:
    outputs/image_transforms/p4_act_vision-train/all
Individual transforms examples saved to:
    outputs/image_transforms/p4_act_vision-train/brightness
⋮
    outputs/image_transforms/p4_act_vision-train/affine
```

Open `outputs/image_transforms/p4_act_vision-train/all/`. Figure&nbsp;1 shows the same kind of draws on the
front frame of chapter&nbsp;1:

<figure markdown>
  ![Six front-camera images of the arm over the cube in a row. The first is the original. The other five are the same scene with its colours shifted: greener, warmer, duller or paler. Four of them are also turned or shifted by a few pixels, leaving thin black wedges at the edges where the image moved. The cube is clearly visible in all six.](figures/augmentation.png){ width="780" }
  <figcaption>One front frame (left) and five draws of LeRobot&nbsp;0.7's default augmentation, three
  transforms each, at the policy's 128&nbsp;pixels enlarged twice. Made by
  <code>tools/p4_lesson_figures.py</code> with a fixed seed.</figcaption>
</figure>

**Explain.** The cube survives every variant: the ranges are chosen to be label-preserving. The affine
shift is often the most visible change, because it moves every pixel, while colour changes leave the layout
alone. Measured over 20&nbsp;episodes and four draws each, the default augmentation changes a front pixel by
15.8 of 255 levels on average, a little more than simply looking at another episode of the task (12.8) and
about a third as much as the `lighting` perturbation at severity&nbsp;2 (48.5). Chapter&nbsp;5 has the full
table.

## Where it runs

By default (`--dataset.image_transforms.backend=dataloader`) the transforms run on the CPU, one frame at a
time, in the data loader's worker processes. On a notebook with 4 CPU cores feeding a T4 that can starve
the GPU. LeRobot&nbsp;0.7 adds `--dataset.image_transforms.backend=gpu`, which leaves the workers to decode
video only and applies the same transforms **batched on the GPU**, each frame still drawing its own subset,
inside the training step. If the notebook's GPU sits idle between steps (chapter&nbsp;4 shows how to tell),
that one flag is the first thing to try.

## What augmentation cannot do

Augmentation only teaches invariance to the changes it makes. Compare its six transforms with the four
visual perturbations of chapter&nbsp;5:

| Exam perturbation | Covered by the defaults? |
| --- | --- |
| `lighting`: light ×0.64–0.78 or ×1.28–1.57, turned 15–30°, tinted | partly: brightness, contrast and hue, but not moved shadows and not as far |
| `camera_pose`: the front camera moved 3–4&nbsp;cm and turned 4.5–6° | partly: affine shifts the image, but a moved camera also changes perspective |
| `distractors`: a new cylinder and sphere on the table | no: nothing in the defaults adds objects |
| `textures`: new table and object surfaces (practice only) | no |

Nothing in the defaults puts a new object in the scene, so whatever your policy does with a distractor it
learned without ever having seen one. That is the subject of chapter&nbsp;5.

## You keep

The augmentation examples in `outputs/image_transforms/`, and a first guess at which exam suite will hurt
most, for your `predictions` reflection.
