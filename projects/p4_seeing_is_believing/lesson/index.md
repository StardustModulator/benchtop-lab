---
title: "P4 · Seeing is believing"
description: Train LeRobot's ACT from the front and wrist cameras instead of object poses, use image augmentation, measure robustness to lighting, camera pose and distractors on held-out seeds, and find out what the wrist camera is worth.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P4 · GPU path
{ .eyebrow }

# Seeing is believing

In P3 your policy was told where the cube was. Here it has to see it. You will train a policy that works
from two small camera images and the SO-101 arm's joint angles, then try to break it with new lighting, a nudged
camera and objects it has never seen, and measure honestly how much each one costs.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>6–8&nbsp;hours of your attention, plus a day or two of unattended runs (two trainings of about 4&nbsp;hours each and the exam grade; estimates, provisional)</dd>
<dt>Compute</dt><dd>A free GPU notebook (Kaggle or Colab, T4); the CPU path works but is very slow</dd>
<dt>Prerequisites</dt><dd>P3 (behaviour cloning, ACT, reading an interval)</dd>
<dt>You hand in</dt><dd>Two checkpoints (graded, not uploaded) · <code>reflections.md</code></dd>
<dt>Graded on</dt><dd>Nominal success, robustness under three visual changes, a wrist-camera ablation</dd>
</dl>

## What you will be able to do

1. **Explain** how a visual encoder turns a camera image into the tokens ACT (Action Chunking with
   Transformers, from P3) attends to, and why images are normalised with ImageNet's statistics (practised by
   hand in chapter&nbsp;4's `see_by_hand.py`, not graded on its own).
2. **Train** ACT from the `front` and `wrist` cameras and the joint state, with LeRobot's image augmentation,
   on a free GPU notebook.
3. **Measure** a policy's robustness to lighting, camera pose and distractors on held-out seeds, and tell a real
   drop from noise.
4. **Recognise** shortcut learning, and **run and interpret** an ablation that tests what a camera contributes.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [From state to pixels](01-from-state-to-pixels.md) | a small vision dataset in `outputs/` |
| 2 | [How a policy sees](02-how-a-policy-sees.md) | a picture of ACT's 34 tokens |
| 3 | [Augmentation](03-augmentation.md) | LeRobot's augmentation examples |
| 4 | [Train on a free GPU](04-train-on-a-gpu.md) | `act_vision` and `act_front_only` checkpoints |
| 5 | [Shortcuts and robustness](05-shortcuts-and-robustness.md) | your written predictions |
| 6 | [Grade and hand in](06-grade-and-hand-in.md) | the report card and `reflections.md` |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p4_seeing_is_believing/` in your copy
of the repository, and writes into its `outputs/` folder; your written answers go in `reflections.md` beside
it. Git ignores both, so nothing you record, train or write is committed by accident. Training happens in a
notebook on a GPU machine (chapter&nbsp;4); you bring the two checkpoints back into `outputs/` to grade them.

```bash
cd projects/p4_seeing_is_believing
mkdir -p outputs
```

## How P4 is graded

Both policies are graded on the same **exam seeds**: 100 held-out episodes of `pick_place` per suite, which
neither you nor the training data has seen. *Success* is the share of episodes in which the cube ends inside
the box, at rest, with no part of the arm touching it; the bars use the lower end of its 95&nbsp;% Wilson interval (the
[Wilson score interval](../../concepts/wilson-interval.md) primer explains why), so a lucky small sample cannot
pass. Grades are cumulative: Merit needs Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | `act_vision` succeeds with a lower bound ≥ 60&nbsp;% on the nominal suite | `benchtop grade` |
| Merit | Pass, plus a mean lower bound ≥ 40&nbsp;% across the `lighting`, `camera_pose` and `distractors` suites (severity&nbsp;2 of 3) | `benchtop grade` |
| | Predictions written before grading, and checked after (≥ 80&nbsp;words) | `reflections.md`, section `predictions` |
| Distinction | Merit, plus the ablation: `act_vision` and `act_front_only` graded on the same seeds of all four suites | `benchtop grade` with both policies |
| | An analysis of the ablation (≥ 250&nbsp;words) | `reflections.md`, section `ablation` |

The exact rules are in [`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p4_seeing_is_believing/rubric.yaml).

!!! warning "The two success bars are provisional"

    The 60&nbsp;% and 40&nbsp;% bars are the plan's values, not yet measured: they stand until a reference
    run of the P4 recipe on a T4 GPU is recorded (ADR-051). If that run shows a bar is out of reach, it moves,
    and this page says so. The ablation and the reflections do not depend on it.

    So far the recipe has been run only at its dry-run size (two training steps per policy), as a test of
    the commands and the hand-in: no trained P4 pair has been graded yet, and no level is claimed for one
    (ADR-067).

## Further reading

- [Visual encoders and image normalisation](../../concepts/visual-encoders.md) and
  [Shortcut learning and out-of-distribution tests](../../concepts/shortcut-learning.md), the two concept
  primers this project adds; [Comparing two policies](../../concepts/comparing-policies.md) for the ablation.
- Zhao et al., [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705)
  (2023), the ACT paper: section&nbsp;IV describes the encoder you train here.
- Geirhos et al., [*Shortcut learning in deep neural networks*](https://arxiv.org/abs/2004.07780) (2020), the
  clearest account of why a network learns the easiest cue that works.
- The [GPU notebooks guide](../../guides/gpu-notebooks.md), for Kaggle and Colab step by step.
