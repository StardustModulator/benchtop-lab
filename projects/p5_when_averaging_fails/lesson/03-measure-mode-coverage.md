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
`AverageOfTwo` plays `act`. The casting is arbitrary: it says nothing about how the real ACT will
behave (chapter&nbsp;4 gives reasons it may collapse instead).

!!! question "Predict"

    For each stand-in: how many of the 30 episodes will succeed, what will its route shares be, and how many
    episodes will touch the wall? Which of Pass and Merit will `diffusion` (`LeftOnly`) meet?

**Run.** From the project folder (`PYTHONPATH` lets the grader import `blends.py`; on Linux without a display,
`MUJOCO_GL=egl` lets it render; leave it out on macOS or Windows, see [Common failures](common-failures.md#could-not-create-an-offscreen-opengl-context)):

```bash
MUJOCO_GL=egl PYTHONPATH=lesson/code uv run benchtop grade practice.yaml \
  -p diffusion=blends:LeftOnly -p act=blends:AverageOfTwo --no-videos --out outputs/benchtop/grade/stand-ins
```

<!-- benchtop:output reference/stand-ins-grade.txt -->
```text
Grading p5_when_averaging_fails · When averaging fails: practice on val seeds
diffusion   blends:LeftOnly
act         blends:AverageOfTwo
run folder  outputs/benchtop/grade/stand-ins
•  nominal  obstacle_place  30 episodes  7 workers
⋮
✓  nominal  obstacle_place  30/30 succeeded  rate 1.0000  95% Wilson interval [0.8865, 1.0000]
•  nominal  obstacle_place  30 episodes  7 workers
⋮
✕  nominal  obstacle_place  0/30 succeeded  rate 0.0000  95% Wilson interval [0.0000, 0.1135]

Suites
Policy      Suite     Successes   Rate   95% interval
─────────────────────────────────────────────────────
diffusion   nominal       30/30   1.00   [0.89, 1.00]
act         nominal        0/30   0.00   [0.00, 0.11]
⋮
Criteria
Level   Criterion                                Status      Detail
────────────────────────────────────────────────────────────────────────────────────────────────────
Pass    success_lb95 on nominal (diffusion)      ✓ met       lower bound of the 95% interval of the
⋮
Merit   route_share per route on nominal         ✕ not met   min share of successes per route over 2
        (diffusion)                                          groups by route (nominal/left 1.00,
        ...                                                  nominal/right 0.00): 0.00 not ≥ 0.25
⋮
Merit   route_share per route on nominal         ✕ not met   max share of successes per route over 2
        (diffusion)                                          groups by route (nominal/left 1.00,
        ...                                                  nominal/right 0.00): 1.00 not ≤ 0.75
⋮
Grade: ✓ Pass
Results: outputs/benchtop/grade/stand-ins/results.json
⋮
real	25m22.134s
```

**Explain.** The collapsed stand-in passes with room to spare: 30 of 30, lower bound 0.89 against the bar's
0.60. Success says nothing more about it. The two *Route share* rows say the rest: every success went left,
so the smaller share is 0.00 (needs at least 0.25) and the larger 1.00 (needs at most 0.75), and Merit is not
met. The averaging stand-in succeeds on none of its 30 episodes; a policy that averages cannot even reach
Pass. Grading took a while: the last line, from the shell's `time`, is the run's wall-clock time on the 8-core
reference machine while other jobs kept it busy, 25&nbsp;minutes, and that run was the resumption of an
interrupted first attempt that had already finished some episodes. Both cameras are rendered on every step (see
[Common failures](common-failures.md#the-grade-is-slow)). The report card, `report.html` in the run folder,
shows the same criteria and adds a *Comparisons* section and the failure taxonomy that chapter&nbsp;6 reads.

## Read it with `mode_coverage.py`

The report card judges the rubric; it does not show where each episode went or how often the wall was hit.
`mode_coverage.py`, in the project folder, reads the same `results.json` and prints, for every policy:
success with its interval, the successes by route and each route's share with its interval, the failures by
route, how many episodes touched the wall and for how many steps, and the mode-coverage verdict. With two
policies it ends with the difference in touching the wall, first policy minus second, with Newcombe's
interval ([Comparing two policies](../../concepts/comparing-policies.md)).

!!! question "Predict"

    The averaging stand-in touched the wall on 277 to 290 steps in chapter&nbsp;2's five episodes. Out of its
    30 practice episodes, how many will touch the wall at all, and what will the last line say?

**Run.**

```bash
uv run python mode_coverage.py outputs/benchtop/grade/stand-ins/results.json
```

<!-- benchtop:output reference/mode-coverage.txt -->
```text
diffusion · 30 episodes of nominal
  success            30/30  1.00 [0.89, 1.00]
  successes by route left 30 · right 0
  left share         1.00 [0.89, 1.00]
  right share        0.00 [0.00, 0.11]
  touched the wall   0/30  0.00 [0.00, 0.11]
  mode coverage      not met: a route has less than 25 % (or more than 75 %) of the successes

act · 30 episodes of nominal
  success            0/30  0.00 [0.00, 0.11]
  failures by route  none 30
  touched the wall   30/30  1.00 [0.89, 1.00]
  steps on the wall  median 286.5 · most 295 (episodes that touched it)
  mode coverage      not measured: no successful episode to take a route

touched the wall, diffusion − act: -1.00 [-1.00, -0.84], a real difference
```

**Explain.** The two failure shapes are now numbers. Collapse: every success on one route (left share 1.00,
interval [0.89, 1.00]) and no contact with the wall. Averaging: no success, every failure with route `none`,
and every episode against the wall for most of its length (median 286.5 steps of 450). The last line
compares the two on touching the wall: −1.00, with an interval that excludes zero by a wide margin, so the
difference is real, not noise. Your own policies will sit somewhere between and around these two corners;
chapter&nbsp;6 reads them with the same tool. A policy that has learned both modes shows success, two
route shares inside the band, and a low share of episodes touching the wall.

**You keep:** the practice report card of the two stand-ins, and `mode_coverage.py`'s reading of it: the
two failure shapes your own policies will be compared with.
