---
title: "P4 · 6. Grade and hand in"
description: Grade the vision policy and its front-only ablation on 100 exam seeds of four suites with benchtop grade, read the robustness profile and the comparison in the report card, and write the predictions and ablation reflections.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Chapter 6
{ .eyebrow }

# Grade and hand in

One command grades both policies on the same held-out seeds; the report card then tells you whether the
wrist camera earned its place.
{ .lead }

## Reflections

Copy `starter/reflections.md` to `reflections.md` in the project folder and answer under its two headings,
kept exactly as shown: the grader finds each answer by its heading. Quote your own numbers, with their intervals.

```markdown
## predictions

(Merit, at least 80 words. Before grading, as numbers: act_vision's success on each of nominal, lighting,
camera_pose and distractors; which perturbation will cost it most and why (chapter 5's pixel-change table
and what augmentation covers, chapter 3); how many points the wrist camera will add on each suite. After
grading: which predictions held and which did not, and what surprised you.)

## ablation

(Distinction, at least 250 words. For each suite, both policies' success with its interval, the
Comparisons section's interval of the difference, and whether the difference is real or could be noise.
Then why removing the wrist camera hurt, or did not, where it did: what each camera sees, what each
perturbation changes in each camera and what the 4 x 4 grid of tokens can carry. Watch two or three failure
videos per policy on the suite that dropped most and say where in the task perception failed. End with one
shortcut either policy might have learned and a test that would expose it.)
```

## The official grade

!!! question "Predict"

    Before the grade runs, reread the `predictions` section of your `reflections.md`: which suite do you
    expect to cost `act_vision` the most, and will `act_front_only` lose more or less under it?

With both checkpoints in `outputs/` (chapter&nbsp;4) and your predictions written:

```bash
uv run benchtop grade . --policy act_vision=outputs/act_vision \
  --policy act_front_only=outputs/act_front_only --device auto
```

This runs 100 exam episodes of each of the four suites for each policy: 800 episodes, each rendering both
cameras on every step (chapter&nbsp;5), so start it on the notebook machine or let it run overnight. Aiming
for Pass or Merit only? Leave out the second `--policy`: those grades need `act_vision` alone, and the run
halves. An interrupted grade resumes when you run the same command again. It writes `results.json` and the
report card (`report.md` and a self-contained `report.html`) into `outputs/benchtop/grade/p4_seeing_is_believing/`.

!!! warning "Not yet run on a trained pair"

    The Pass and Merit bars are provisional (see [How P4 is graded](index.md#how-p4-is-graded)). So far this
    command has been run only on dry-run checkpoints (two training steps each): the grading mechanics ran
    end to end, but none of the three bars has been tested on a trained pair (ADR-067).

## Reading the report card

Three parts of the report card answer this project's questions.

**The grade table** lists every criterion of the [rubric](index.md#how-p4-is-graded) with the measured value
and whether it was met. The Merit bar is a mean of three lower bounds, so one weak suite can be carried by two
strong ones, but not far: a suite at 10&nbsp;% needs the other two to average 55&nbsp;%.

**Robustness** shows each suite's success for each policy beside the nominal one, with intervals: your
*robustness profile*. A drop counts only if the intervals say so. For example, two suites of 100 episodes at
80&nbsp;% and 70&nbsp;% overlap (lower bounds 71&nbsp;% and 60&nbsp;%), so a 10-point drop on 100 seeds may be noise; the
comparison below is the sharper test.

**Comparisons** sets `act_vision` against `act_front_only` on the same seeds of each suite. For each suite
it gives an interval for the *difference* of the two success rates (Newcombe's method, which treats the two
runs as independent and so is cautious when, as here, they share seeds) and names one policy better only
when that interval excludes zero: a fairer test than checking whether two separate intervals
overlap. The [Comparing two policies](../../concepts/comparing-policies.md) primer explains it.

!!! tip "Look before you write"

    Open two or three failure videos from the suite that dropped most, for each policy, before you write the
    `ablation` reflection. The failure taxonomy (`missed_grasp`, `dropped_in_transport`, `wrong_object`, ...) tells you *where* in the
    task perception failed: a missed grasp near the cube is a different story from wandering to the wrong
    object.

## Hand in

```text
projects/p4_seeing_is_believing/
  reflections.md              predictions and ablation
  outputs/act_vision/         the front-and-wrist checkpoint
  outputs/act_front_only/     the front-only checkpoint
  outputs/benchtop/grade/p4_seeing_is_believing/   results.json and the report card
```

Your grade is in the report card. The run records the hash of the rubric, of each checkpoint and of the exam
seed list, so anyone can rerun the same command and check it.

## You keep

A vision policy with an honest robustness profile, and a measured answer to "what is the wrist camera worth?"
Next, P5 asks what happens when the demonstrations themselves disagree.
