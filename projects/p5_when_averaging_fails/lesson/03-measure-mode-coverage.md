---
title: "P5 · 3. Measure mode coverage"
description: Route shares, mode coverage and contact with the wall, measured by grading two scripted stand-ins (a collapsed policy and an averaging one) on the practice seeds and reading the result with mode_coverage.py.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Chapter 3
{ .eyebrow }

# Measure mode coverage

A success rate cannot tell a policy that has learned both routes from one that has learned only one. This
chapter adds the measurements that can, and tries them on two policies whose answers you already know.
{ .lead }

## Three numbers besides success

Chapter&nbsp;2 met two ways to fail this project. A policy can **average** the routes: it ends against the
wall with route `none`. Or it can **collapse** onto one mode: it learns one route, takes it every time and
succeeds, but it has thrown away half of what the demonstrations showed. Three numbers tell them apart:

- **Route share.** Of the *successful* episodes, the fraction that went left, and the fraction that went
  right. Failures are left out: a failed episode has not shown which route the policy can complete.
- **Mode coverage.** P5's Merit rule: both routes used, and each between 25&nbsp;% and 75&nbsp;% of the
  successes. The rule is checked on the share itself, the point estimate, not on its interval.
- **Touched the wall.** The fraction of *all* episodes in which, on at least one control step, the arm or the
  cube touched the wall. An averaging policy touches it almost every episode; a clean one hardly ever.

Why a band and not "exactly 50&nbsp;%"? A policy that truly picks each route half the time still produces an
uneven split on a finite exam, as a fair coin does; the band leaves room for that, while still failing a
policy that takes one route more than three times as often as the other. The share comes with a 95&nbsp;% Wilson
interval, like success, so you can see how much room chance leaves for your number of successes.

## Grade two stand-ins

You have no trained policy yet, but `blends.py` (chapter&nbsp;2) has two that behave exactly like the two
failures: `LeftOnly` has collapsed onto the left route, and `AverageOfTwo` averages. Grading them shows what
each failure looks like on a report card, before you meet one of your own.

The practice rubric, `practice.yaml`, has the exam's conditions and bars on 30 `val` seeds, which you may
grade as often as you like; the exam seeds are for the final grade only. It grades two policies, by the
names the exam uses, so the stand-ins take those names here: `LeftOnly` plays `diffusion`, and
`AverageOfTwo` plays `act`.

!!! question "Predict"

    For each stand-in: how many of the 30 episodes will succeed, what will its route shares be, and how many
    episodes will touch the wall? Which of Pass and Merit will `diffusion` (`LeftOnly`) meet?

**Run.** From the project folder (`PYTHONPATH` lets the grader import `blends.py`; on Linux without a display,
`MUJOCO_GL=egl` lets it render; leave it out on macOS or Windows, see [Common failures](common-failures.md#could-not-create-an-offscreen-opengl-context)):

```bash
MUJOCO_GL=egl PYTHONPATH=lesson/code uv run benchtop grade practice.yaml \
  -p diffusion=blends:LeftOnly -p act=blends:AverageOfTwo --no-videos --out outputs/benchtop/grade/stand-ins
```

GRADE_OUTPUT

## Read it with `mode_coverage.py`

MODE_COVERAGE

**You keep:** the practice report card of the two stand-ins, and `mode_coverage.py`'s reading of it: the
two failure shapes your own policies will be compared with.
