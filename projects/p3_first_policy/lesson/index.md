---
title: "P3 · Your first policy"
description: Train two behaviour-cloning policies for pick_place on a CPU (an MLP and ACT, from joint state and object poses), watch compounding error happen, and grade them honestly on 100 held-out seeds.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P3 · CPU path
{ .eyebrow }

# Your first policy

By the end of this project you will have trained two policies that pick up a cube and place it in a box,
measured how often each one succeeds on seeds it has never seen, and explained why a policy with a tiny
training loss can still fail half the time.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>6–9&nbsp;hours, of which about 3½&nbsp;hours is computing you can leave running, plus about 2¼&nbsp;hours if the hand-in grade films failures (measured on a shared 8-core machine; a 4-core laptop may need longer)</dd>
<dt>Compute</dt><dd>A CPU with 4 or more cores and 8&nbsp;GB of memory; no GPU</dd>
<dt>Prerequisites</dt><dd><a href="../p0_setup/">P0</a> (install, datasets); Python; the idea of a loss function</dd>
<dt>You hand in</dt><dd>Two checkpoints (graded by <code>benchtop grade</code>) · <code>outputs/scaling.svg</code> · <code>outputs/scaling.json</code> · <code>reflections.md</code></dd>
<dt>Graded on</dt><dd>The better policy's success lower bound ≥ 0.30 on 100 exam seeds of <code>pick_place</code></dd>
</dl>

## What you will be able to do

1. **Train** a behaviour-cloning MLP and an ACT policy from joint state and object poses with LeRobot's own
   `lerobot-train`, and **explain** behaviour cloning as supervised learning.
2. **Read** a dataset's normalisation statistics and **explain** what the policy sees as input.
3. **Grade** a policy on held-out seeds and **interpret** its success rate, 95% interval, stage funnel and
   failure categories.
4. **Diagnose** compounding error from a grade, and **explain** how noise-injected demonstrations, action
   chunking and temporal ensembling change it.
5. **Compare** two policies with an interval for their difference, and **design** a data-scaling experiment
   with predictions recorded before it runs.

The rubric grades training and grading (objectives 1 and 3) through the exam, and comparing and the
scaling experiment (5) through the comparison, the scaling files and your reflections, which also draw on
compounding error (4). Objective 2, temporal ensembling and behaviour cloning as supervised learning are
practised in the predict–explain blocks and are not graded.

## The chapters

Work through them in order; the long runs are marked, so you can start one and read on while it trains.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Demonstrations and what the policy sees](01-demonstrations.md) | `outputs/demos-noise/` |
| 2 | [Train an MLP](02-train-an-mlp.md) | `outputs/train/mlp/` |
| 3 | [Grade it and read the report](03-grade-and-read-the-report.md) | a practice grade |
| 4 | [Compounding error](04-compounding-error.md) | your answer to "why not more clean data?" |
| 5 | [Action chunking and ACT](05-action-chunking-and-act.md) | `outputs/train/act/` |
| 6 | [Compare the two on the exam](06-compare-on-the-exam.md) | the official grade of both policies |
| 7 | [The scaling experiment](07-scaling-experiment.md) | `outputs/scaling.json`, `outputs/scaling.svg` |
| 8 | [Hand-in](08-hand-in.md) | `reflections.md` |

When something does not work, see [Common failures](common-failures.md). The concept primers behind the
lesson are [Behaviour cloning and compounding error](../../concepts/behaviour-cloning.md),
[Action chunking](../../concepts/action-chunking.md), [Normalization statistics](../../concepts/normalization.md),
the [Wilson score interval](../../concepts/wilson-interval.md) and
[Comparing two policies](../../concepts/comparing-policies.md).

## Where you work

Every command runs from the project folder, `projects/p3_first_policy/` in your copy of the repository, and
writes into its `outputs/` folder; your written answers go in `reflections.md` beside it. Git ignores both.

```bash
cd projects/p3_first_policy
mkdir -p outputs
```

## How P3 is graded

You hand in two policies, named `mlp` and `act`, and grade them together. Grades are cumulative: Merit needs
Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | The better of your two policies reaches a Wilson 95% lower bound ≥ 0.30 on the 100 exam seeds of `pick_place` (39 or more successes) | `benchtop grade` |
| Merit | Pass, plus both policies compared on the same exam seeds, with the interval of their difference | `benchtop grade`, both policies in one run |
| | Your reading of that comparison: intervals, funnels, failure categories, a likely cause (≥ 80&nbsp;words) | `reflections.md`, section `exam_comparison` |
| | The scaling experiment: at least 3 dataset sizes (25, 50 and 100 demonstrations) trained and practice-graded, each prediction saved before its run | `outputs/scaling.json` and the runs it names in `outputs/scaling/` |
| | The scaling plot | `outputs/scaling.svg` |
| | Your predictions, written before the runs (≥ 40&nbsp;words) | `reflections.md`, section `scaling_prediction` |
| Distinction | Merit, plus a written explanation of the scaling result (≥ 200&nbsp;words) | `reflections.md`, section `scaling_explanation` |

The exact rules are in [`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p3_first_policy/rubric.yaml).
The Pass bar is **calibrated**: it was set against measured reference runs (for instructors: ADR-048 and ADR-055 in the [design decisions](../../DECISIONS.md)). The
reference recipe, the MLP of chapter 2, succeeds on 54 of the 100 exam seeds (lower bound 0.44); two more
training runs of the same recipe with other seeds are in
[`baselines/calibration/p3-seeds.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-seeds.json).
There is no success bar beyond Pass on a CPU: Merit and Distinction reward the experiment and the reasoning.

!!! note "Starter code"

    The project folder's `starter/` holds a `reflections.md` template with the three headings the grader
    looks for, and `scaling.py`, the script that runs chapter 7's experiment and writes Merit's
    `outputs/scaling.json` and `outputs/scaling.svg`. The grader measures the two scaling checks from those
    files and the runs they name. Everything else you do with the commands the chapters show.

!!! info "ACT from state on a GPU (optional, provisional)"

    The original plan's bars for ACT-state (lower bound ≥ 0.60 for Pass and ≥ 0.80 for Distinction) belong to a
    GPU recipe that has not been written or measured yet. They are not part of this rubric.

## Further reading

- The [Hugging Face Robotics Course](https://huggingface.co/learn/robotics-course/unit0/1), the units on
  imitation learning.
- The [LeRobot documentation](https://huggingface.co/docs/lerobot), for `lerobot-train` and ACT.
- S. Ross, G. Gordon and J. A. Bagnell, *A reduction of imitation learning and structured prediction to
  no-regret online learning*, AISTATS 2011: the paper behind "compounding error".
- T. Z. Zhao et al., *Learning fine-grained bimanual manipulation with low-cost hardware*, RSS 2023: ACT.
