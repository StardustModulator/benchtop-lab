---
title: "P5 · 6. Grade and hand in"
description: Grade Diffusion Policy and ACT on the same 100 exam seeds with benchtop grade, read success, mode coverage and contact with the wall from the report card and mode_coverage.py, and write the predictions and collisions reflections.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Chapter 6
{ .eyebrow }

# Grade and hand in

The exam answers three questions with numbers: does Diffusion Policy succeed, does it use both routes, and
does it touch the wall less than ACT? This chapter runs it, shows where each answer is, and asks you to
explain the third.
{ .lead }

## Reflections

Write `reflections.md` in the project folder with the two headings below exactly as shown: the grader finds
each answer by its heading. `starter/reflections.md` is that file with the prompts as comments; copy it to the
project folder and write under each heading. Quote your own numbers, with their intervals.

```markdown
## predictions

(Merit, at least 80 words. Written before grading, as numbers: each policy's exam success; the share of
each policy's successes that go left; the share of each policy's episodes that touch the wall; and why
you expect ACT and Diffusion Policy to differ, or not. After grading: which predictions held and which
did not.)

## collisions

(Distinction, at least 250 words. Which path both policies took: the GPU path from the cameras, or the
CPU path from the object poses; both must take the same one, or the comparison is not fair. Both policies' rate of touching the wall with its interval, Newcombe's
interval of the difference, and whether the difference is real or could be noise. Then why the policy that
touches the wall more does so, from how each turns an observation into actions (regression with a latent
fixed at zero, against sampling by denoising); where along the path it happens; what you would change to
reduce it; and what each policy costs when it acts (network passes per episode, chapter 4).)
```

## The official grade

With both checkpoints in `outputs/` (chapter&nbsp;5) and your predictions written:

```bash
uv run benchtop grade . --policy diffusion=outputs/diffusion --policy act=outputs/act --device auto
```

This runs 100 exam episodes for each policy, each rendering both cameras on every step, so let it run
overnight (chapter&nbsp;3 quotes the time of a practice grade of 60 episodes). Aiming for Pass or Merit
only? Leave out the second `--policy`: those grades need `diffusion` alone, and the run halves. An
interrupted grade resumes when you run the same command again. It writes `results.json` and the report card
(`report.md` and a self-contained `report.html`) into `outputs/benchtop/grade/p5_when_averaging_fails/`.

## Reading the report card

Three parts of the report card answer this project's questions.

**The grade table** lists every criterion of the [rubric](index.md#how-p5-is-graded) with the measured value
and whether it was met. Mode coverage appears as two rows, *Route share*: the smaller of the two routes'
shares must be at least 25&nbsp;%, and the larger at most 75&nbsp;%. Both are shares of the *successful*
episodes, so a policy with few successes has a noisy share; chapter&nbsp;3 shows the interval behind it.

**Comparisons** sets `diffusion` against `act` on the same seeds. It gives an interval for the *difference*
of the two success rates (Newcombe's method) and names one policy better only when that interval excludes
zero. The [Comparing two policies](../../concepts/comparing-policies.md) primer explains it.

**The failure taxonomy** sorts each policy's failed episodes into categories. On this task the one to look at
is *Collision* (the arm or the cube ran into the wall); a policy that averages the two routes, as in
chapter&nbsp;2, fails there almost every time. A failure counts as a collision only after at least three
control steps in contact, so a failed episode that grazed the wall once is filed under another category while
still counting as "touched the wall" below: the two numbers measure different things.

The report card does not list routes or the rate of touching the wall for *every* episode, successful or
not; `mode_coverage.py` reads both from the same `results.json`, as in chapter&nbsp;3:

```bash
uv run python mode_coverage.py outputs/benchtop/grade/p5_when_averaging_fails/results.json
```

Its last line is the number your `collisions` reflection starts from: the difference in the share of
episodes that touched the wall, `diffusion` minus `act`, with its interval and whether it is real.

!!! tip "Look before you write"

    Open two or three failure videos of each policy before you write the `collisions` reflection, and look
    at *where* the arm meets the wall: at the moment the two routes part (just after the lift), halfway
    around an end, or while setting the cube down. A policy that hesitates between the routes meets the
    wall in the middle; one that commits but cuts the corner meets it at an end.

## Hand in

```text
projects/p5_when_averaging_fails/
  reflections.md          predictions and collisions
  outputs/diffusion/      the Diffusion Policy checkpoint
  outputs/act/            the ACT checkpoint
  outputs/benchtop/grade/p5_when_averaging_fails/   results.json and the report card
```

Your grade is in the report card. The run records the hash of the rubric, of each checkpoint and of the exam
seed list, so anyone can rerun the same command and check it.

## You keep

A policy that commits to one way around an obstacle, a measurement of how often it takes each, and a
measured answer to "does this policy average?" Next, P6 adds a sentence to the observation: the instruction
decides which answer is right.
