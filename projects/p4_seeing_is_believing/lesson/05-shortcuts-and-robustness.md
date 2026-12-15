---
title: "P4 · 5. Shortcuts and robustness"
description: What shortcut learning is, why a policy that works on the training distribution can fail on a small visual change, how the four visual perturbation families change each camera's pixels (measured), and how to practise a robustness profile on validation seeds before the exam.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Chapter 5
{ .eyebrow }

# Shortcuts and robustness

A policy that succeeds on the seeds it was tested on has shown one thing: that it works *there*. This
chapter changes what the cameras see, one factor at a time, and asks what the policy really learned to look
at.
{ .lead }

## Shortcut learning

A network learns whatever cue predicts its training targets most easily. When an easy cue happens to
coincide with the right one in every training example, the network may learn the easy one; this is
**shortcut learning**. In 200 demonstrations recorded under one light, "the cube is the small orange blob
just this bright" is as good a rule as "the cube is the cube". The first rule breaks when the light changes.

Shortcuts are invisible on data that looks like the training data. They show up only **out of
distribution** (OOD): on inputs that differ from the training data in some controlled way. So the exam does
not only replay nominal episodes; it repeats them with one visual factor changed. Because those factors
change *only* the images (the primer on [shortcut learning](../../concepts/shortcut-learning.md) explains how), an
episode is physically identical with and without them: the same cube pose, the same actions lead to the same
outcome. Any drop in success is the policy's perception failing, nothing else.

<figure markdown>
  ![Ten camera images in two rows of five, all showing the arm over the cube at the same moment of the same episode. Columns from left: nominal; lighting, where a bright cool light washes the table out to near white and moves the shadows; camera pose, where the front view is shifted and turned slightly; distractors, where a teal cylinder and a purple sphere stand beside the cube; textures, where the table is dark green. In the bottom wrist row the cube is large in every image; the camera-pose image is identical to nominal, and the sphere appears at the edge of the distractors image.](figures/perturbations.png){ width="780" }
  <figcaption>One moment of seed&nbsp;7, nominal and under each visual family at severity&nbsp;2 of 3. Columns:
  nominal, <code>lighting</code>, <code>camera_pose</code>, <code>distractors</code>, <code>textures</code>.
  Top: <code>front</code>; bottom: <code>wrist</code>. The physics, and so the arm's pose, is the same in all
  five.</figcaption>
</figure>

## How much does each change move the pixels?

!!! question "Predict"

    For each family at severity&nbsp;2, guess the share of the front image's pixels that visibly change.
    Then rank the four families by how much you think each will cost a policy trained with augmentation.
    Will the most pixels changed mean the biggest drop?

**Run.** `tools/p4_lesson_figures.py` renders the first frame of 20&nbsp;episodes (seeds 0–19) nominal and
under every family and severity, and compares each pair of images pixel by pixel. A pixel counts as
*visibly changed* when any colour channel moves by more than 32 of 255 levels:

```bash
MUJOCO_GL=egl uv run python ../../tools/p4_lesson_figures.py --out outputs/pixel-change
```

It takes about 3&nbsp;minutes; `--out` writes the figures to `outputs/pixel-change/lesson/figures/` and the
measurements to `outputs/pixel-change/reference/pixel-change.json`, instead of over the lesson's own copies. The table below is the recorded run.

| Change | Severity | Front, mean | Front, visible | Wrist, mean | Wrist, visible |
| --- | ---: | ---: | ---: | ---: | ---: |
| another episode | – | 12.8 | 15.6&nbsp;% | 19.2 | 21.9&nbsp;% |
| augmentation | – | 15.8 | 13.6&nbsp;% | 15.1 | 9.2&nbsp;% |
| lighting | 1 | 25.6 | 48.5&nbsp;% | 24.6 | 51.3&nbsp;% |
| lighting | 2 | 48.5 | 91.1&nbsp;% | 47.0 | 88.2&nbsp;% |
| lighting | 3 | 68.1 | 94.2&nbsp;% | 66.9 | 91.6&nbsp;% |
| camera_pose | 1 | 17.9 | 22.6&nbsp;% | 0.0 | 0.0&nbsp;% |
| camera_pose | 2 | 20.9 | 26.4&nbsp;% | 0.0 | 0.0&nbsp;% |
| camera_pose | 3 | 23.7 | 30.1&nbsp;% | 0.0 | 0.0&nbsp;% |
| distractors | 1 | 1.1 | 1.1&nbsp;% | 0.5 | 0.5&nbsp;% |
| distractors | 2 | 1.9 | 2.2&nbsp;% | 1.2 | 1.4&nbsp;% |
| distractors | 3 | 2.7 | 2.9&nbsp;% | 2.2 | 2.3&nbsp;% |
| textures | 1 | 6.5 | 0.0&nbsp;% | 6.8 | 0.0&nbsp;% |
| textures | 2 | 33.9 | 50.1&nbsp;% | 37.4 | 53.0&nbsp;% |
| textures | 3 | 46.1 | 58.0&nbsp;% | 50.5 | 60.7&nbsp;% |

*Mean* is the mean change in levels of 255 per channel; *visible* is the share of visibly changed pixels; *another episode* compares each seed with a different nominal
episode, and *augmentation* averages four draws of LeRobot's defaults per frame. The numbers are recorded in
`reference/pixel-change.json`.

**Explain.** Three things stand out.

- **Pixel distance is not difficulty.** `lighting` at severity&nbsp;2 changes 91&nbsp;% of the front pixels,
  yet every object stays where it was (only shadows move), and augmentation has shown the policy dimmer,
  brighter and tinted frames, though not as dim or bright as these (×0.64–0.78 or ×1.28–1.57 against
  augmentation's ×0.8–1.2), so do not expect it to be free. `distractors` change about 2&nbsp;% of the pixels, and at severity&nbsp;2 their colours
  are kept at least 45° of hue away from the cube and the box. Yet nothing in training ever put a third object
  on the table: a policy that learned "reach for the object that is not the box" now has three candidates and
  has never had to choose. (Severity&nbsp;3, which the exam does not use, adds a near-copy of the cube.) The
  family with the fewest changed pixels can still be the most damaging.
- **The wrist camera is immune to `camera_pose`.** It rides on the gripper, so a knocked tripod does not move
  it: 0.0 change at every severity. A policy that leans on the wrist view near the cube should lose less
  under `camera_pose` than one that sees only the front.
- **The wrist sees little of the table at the start.** At the first frame it shows the distractors rarely and
  barely (1.2 levels). Near the cube it sees more of them (the sphere at the edge of the figure), so its
  exposure depends on where the gripper goes.

## Practise on validation seeds

The exam's seeds are for the official grade only. `practice.yaml` in the project folder repeats the exam's
conditions on 30 **validation** seeds per suite, which you may grade as often as you like, and adds
`textures`, which the exam leaves out:

```bash
uv run benchtop grade practice.yaml --policy act_vision=outputs/act_vision \
  --policy act_front_only=outputs/act_front_only --device auto --out outputs/practice
```

Grading renders both cameras on every step. On a machine without a GPU that dominates the cost: at P0's
measured 285&nbsp;ms a step, one 450-step episode can spend two minutes rendering, and this practice run has
300 episodes (two policies, five suites, 30 each), shared among your CPU cores. On a notebook GPU with
`MUJOCO_GL=egl`, MuJoCo renders on the GPU and should be much faster, but we have not measured that yet.
Either way, practise first with fewer episodes, e.g. `--episodes 10`, to see the shape of the profile before
you trust its numbers. With 30 episodes per suite the intervals are wide
(30 out of 30 has a lower bound of 89&nbsp;%, 20 out of 30 one of 49&nbsp;%), so treat a practice profile as
a hint, not a result.

## Write your predictions now

Before chapter&nbsp;6, copy the template into the project folder (`cp starter/reflections.md reflections.md`)
and write its `predictions` section ([chapter&nbsp;6](06-grade-and-hand-in.md#reflections) shows both
headings): your expected success for `act_vision` on each suite, which
suite will cost most and why, and what the wrist camera will add. Write them *before* the official grade, and
do not edit them afterwards; after grading, add a paragraph saying which held.

## You keep

The pixel-change table, your practice profile (optional) and the `predictions` section of `reflections.md`.
