---
title: "P3 · 3. Grade it and read the report"
description: Practice-grade the MLP on 30 held-out seeds with benchtop grade, and read the result like a scientist, with its 95% interval, stage funnel and failure categories.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 3 of 8
{ .eyebrow }

# Grade it and read the report

The only honest measure of a policy is to run it on starting positions it has never seen and count how often
it succeeds. `benchtop grade` does that, and reports the count with an interval, the stage where each failure
happened and a name for each kind of failure.
{ .lead }

## Practice seeds and exam seeds

P3's rubric has two suites of `pick_place` episodes:

| Suite | Seeds | Episodes | Use it for |
| --- | --- | --- | --- |
| `practice` | the `val` split | 30 | every check while you work: a minute or two per policy |
| `nominal` | the `exam` split | 100 | the official grade, once, at the end (chapter 6) |

A **seed** fixes an episode's random start: where the cube and the box are. The three splits, `train` (your
demonstrations), `val` and `exam`, never share a seed, so neither suite contains a start your policy was
trained on. Keeping the exam for the end matters: if you adjust your recipe until the exam number looks good,
part of that number is luck you selected for, and it no longer predicts how the policy does on new seeds.

## Grade on the practice seeds

```bash
uv run benchtop grade . --policy mlp=outputs/train/mlp/checkpoints/last/pretrained_model \
  --suites practice --no-videos --workers 1
```

- `.` is the project folder: the grader reads `rubric.yaml` there.
- `--policy mlp=PATH` names the policy `mlp`, as the rubric expects.
- `--suites practice` runs only the practice suite. The grader says so and labels the result *not official*.
- `--no-videos` skips filming failures, which makes a practice grade faster. Leave it out (and set
  `MUJOCO_GL=egl` on Linux) when you want to watch what went wrong.
- `--workers 1` runs one episode at a time; the default uses all but one of your cores.

It took 21 seconds here. The output, trimmed to the parts this chapter reads (the whole grade is recorded in
[`baselines/calibration/p3-lesson.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-lesson.json); it matches the calibration grade of the same checkpoint in
[`p3-resume.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-resume.json)):

```text
Grading p3_first_policy · Your first policy
mlp         outputs/train/mlp/checkpoints/last/pretrained_model
run folder  outputs/benchtop/grade/p3_first_policy-practice
▲ Practice run (--suites practice): the grade shows what these episodes would earn, not an official
grade.
•  practice  pick_place  30 episodes  1 worker
✓  seed 1000000000  succeeded  stage release  269 steps
✓  seed 1000000001  succeeded  stage release  265 steps
✕  seed 1000000002  failed  stage reach  450 steps
✕  seed 1000000003  failed  stage reach  450 steps
✓  seed 1000000004  succeeded  stage release  277 steps
…
•  practice  pick_place  14/30 succeeded  rate 0.4667  95% Wilson interval [0.3023, 0.6386]

Suites
Policy   Suite      Successes   Rate   95% interval
───────────────────────────────────────────────────
mlp      practice       14/30   0.47   [0.30, 0.64]
```

Below that comes a table of the rubric's criteria. On a practice run of one policy, every one of them is
`✕ not met`, with a reason such as `suite nominal was not run for policy mlp`: Pass is measured on the exam,
with both policies. That is expected; see [Common failures](common-failures.md#suite-nominal-was-not-run).

!!! question "Predict"

    Compare 14 of 30 with what you predicted at the end of chapter 2. Then predict this: if you graded the
    same policy on 30 *different* unseen seeds, would you expect 14 again? What range would not surprise
    you?

??? example "Explain"

    A 95% interval is the range of true success rates that could plausibly have produced this count; the
    95% Wilson interval answers the second question: [0.30, 0.64]. Thirty episodes cannot pin the
    success rate down more precisely than that; a policy whose true rate is 35% and one whose true rate is
    60% could both plausibly have produced 14 of 30. On the exam's 100 seeds (chapter 6) this same
    checkpoint succeeded 54 times, interval [0.44, 0.63]: inside the practice interval, and narrower, because
    100 episodes carry more information than 30 (the width shrinks roughly with $1/\sqrt{n}$). The
    [Wilson interval primer](../../concepts/wilson-interval.md) derives it.

    As for chapter 2's question: a loss of 0.015 bought a policy that fails about half the time. Most
    people's first prediction is far higher. Chapter 4 explains the gap.

## Where the episodes failed

The run folder holds the full record: `results.json` (every episode) and `report.html` (the report card;
open it in a browser). Two parts of the report explain *how* a policy fails, which tells you more than how
often.

**The stage funnel.** `pick_place` has five stages, reach → grasp → transport → place → release, and the
funnel counts how many episodes reached each one. This practice run:

| Stage | Episodes that got there |
| --- | ---: |
| reach | 30 |
| grasp | 18 |
| transport | 15 |
| place | 14 |
| release | 14 |

Twelve episodes never got the cube into the gripper; of the 18 that grasped it, 14 finished.

**Failure categories.** Each failed episode gets one name from the
[failure taxonomy](../../concepts/failure-taxonomy.md), checked in a fixed order so that, for example, an arm
that shakes until it drops the cube counts as `jitter` (the arm oscillating back and forth without making
progress), not as a drop. Here: `missed_grasp` 9, `jitter` 4,
`dropped_in_transport` 2, `misplaced` 1.

!!! question "Predict"

    Before chapter 4: which of these four categories do you think more demonstrations would fix, and which
    would need a different kind of data or a different policy?

Keep your answer: chapter 4 tests it against measured runs.

## What to take away

- A success rate is a count with an interval. Write "14/30 (95% interval 0.30–0.64)", not "47%".
- The grade decides on the **lower bound** of that interval, so a lucky small sample cannot pass. P3's Pass
  needs a lower bound of 0.30 on the 100 exam seeds: 39 successes.
- The funnel and the categories say what to fix. A policy that never grasps needs a different fix from one
  that grasps and drops.
