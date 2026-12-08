---
title: "P5 · When averaging fails"
description: See why a policy trained by squared error drives the cube into the wall when demonstrations go around it both ways, measure mode coverage, and compare Diffusion Policy with ACT on the same data and exam seeds.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P5 · GPU path
{ .eyebrow }

# When averaging fails

A wall stands between the cube and the goal. Half the demonstrations carry the cube around its left end, half
around its right end, and both are right. A policy that learns "the average of what the demonstrations did"
learns to go straight through the middle. In this project you watch that happen, measure it, and train a
policy that picks one way and commits to it.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>5–7&nbsp;hours of your attention, plus a day or two of unattended runs (two trainings of about 4&nbsp;hours each and the exam grade; estimates, provisional)</dd>
<dt>Compute</dt><dd>A free GPU notebook (Kaggle or Colab, T4); or a CPU path from object poses (untimed; graded the same way)</dd>
<dt>Prerequisites</dt><dd>P3 (behaviour cloning, ACT, reading an interval); P4 helps for the GPU notebook</dd>
<dt>You hand in</dt><dd>Two checkpoints (graded, not uploaded) · reflections.md</dd>
<dt>Graded on</dt><dd>Diffusion Policy's success, the share of each route, a collision comparison with ACT</dd>
</dl>

## What you will be able to do

1. **Explain** what a multimodal action distribution is, and why a policy trained with mean squared error
   regresses to the mean of its modes.
2. **Measure** mode coverage: which route each successful episode took, each route's share with its
   interval, and how often a policy touches the wall.
3. **Explain** how ACT's latent variable and Diffusion Policy's denoising each deal with more than one right
   answer, and what each costs when the robot acts.
4. **Train** Diffusion Policy and ACT on the same demonstrations, grade both on the same exam seeds and
   argue from the numbers which one averages.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Two ways around the wall](01-two-ways-around.md) | 20 two-route demonstrations in `outputs/` |
| 2 | [Regression to the mean](02-regression-to-the-mean.md) | a picture of the averaged path |
| 3 | [Measure mode coverage](03-measure-mode-coverage.md) | a practice report card and `mode_coverage.py`'s reading of it |
| 4 | [Latents and denoising](04-latents-and-denoising.md) | LeRobot's settings for both policies |
| 5 | [Train both on a free GPU](05-train-both.md) | `diffusion` and `act` checkpoints, and your predictions |
| 6 | [Grade and hand in](06-grade-and-hand-in.md) | the report card and `reflections.md` |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p5_when_averaging_fails/` in your copy
of the repository, and writes into its `outputs/` folder; your written answers go in `reflections.md` beside
it. Git ignores both, so nothing you record, train or write is committed by accident. Training happens in a
notebook on a GPU machine (chapter&nbsp;5); you bring the two checkpoints back into `outputs/` to grade them.

```bash
cd projects/p5_when_averaging_fails
mkdir -p outputs
```

## How P5 is graded

Both policies are graded on the same **exam seeds**: 100 held-out episodes of `obstacle_place`, which neither
you nor the training data has seen. *Success* is the share of episodes in which the cube goes around one end of
the wall and ends inside the goal circle, at rest, with no part of the arm touching it; the Pass bar uses the lower end of its 95&nbsp;% Wilson
interval (the [Wilson score interval](../../concepts/wilson-interval.md) primer explains why), so a lucky small
sample cannot pass. A **route share** is the fraction of the *successful* episodes that went around one end of
the wall. Grades are cumulative: Merit needs Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | `diffusion` succeeds with a lower bound ≥ 60&nbsp;% | `benchtop grade` |
| Merit | Pass, plus mode coverage: `diffusion`'s successes use both routes, each between 25&nbsp;% and 75&nbsp;% of them | `benchtop grade` |
| | Predictions written before grading, and checked after (≥ 80&nbsp;words) | `reflections.md`, section `predictions` |
| Distinction | Merit, plus the comparison: `diffusion` and `act` graded on the same exam seeds | `benchtop grade` with both policies |
| | An analysis of how often each touches the wall, and why (≥ 250&nbsp;words) | `reflections.md`, section `collisions` |

The exact rules are in [`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p5_when_averaging_fails/rubric.yaml).

!!! warning "The success and route-share bars are provisional"

    The 60&nbsp;% bar and the 25–75&nbsp;% band are the plan's values, not yet measured: they stand until a
    reference run of the P5 recipe on a T4 GPU is recorded (ADR-051). If that run shows a bar is out of reach,
    it moves, and this page says so. The comparison and the reflections do not depend on it.

## Further reading

- [Multimodal demonstrations](../../concepts/multimodal-actions.md) and
  [Diffusion Policy](../../concepts/diffusion-policy.md), the two concept primers this project adds;
  [Action chunking](../../concepts/action-chunking.md) for ACT and
  [Comparing two policies](../../concepts/comparing-policies.md) for the collision comparison.
- Chi et al., [*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*](https://arxiv.org/abs/2303.04137)
  (2023): its Push-T task has the same left-or-right choice, and it compares policies that keep both modes
  with ones that collapse to one or fail to commit.
- Zhao et al., [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705)
  (2023), the ACT paper: its CVAE is the latent you meet in chapter&nbsp;4.
- Bishop, [*Mixture Density Networks*](https://research.aston.ac.uk/en/publications/mixture-density-networks)
  (1994), the first clear statement of why squared error fails on many-valued answers.
- The [GPU notebooks guide](../../guides/gpu-notebooks.md), for Kaggle and Colab step by step.
