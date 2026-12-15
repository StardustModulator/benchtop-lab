---
title: "P2 · Demonstrations that teach"
description: Record pick-and-place demonstrations with a scripted expert and by teleoperation, measure their coverage and consistency, trim and filter them, and use the dataset doctor to find three planted problems.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P2 · Laptop path
{ .eyebrow }

# Demonstrations that teach

A **policy** (the program, here a neural network, that turns what the robot observes into its next action)
can only be as good as the demonstrations it copies. By the end of this project you will have a
100-episode `pick_place` dataset that passes a quality gate, a dataset you recorded by hand, and the eye to
find what is wrong with someone else's data before a policy learns it.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>4–6&nbsp;hours, of which under 1&nbsp;hour is computing</dd>
<dt>Compute</dt><dd>Any laptop; no GPU</dd>
<dt>Prerequisites</dt><dd><a href="../p0_setup/">P0 · Setup and tour</a>; P1 helps but is not required</dd>
<dt>You hand in</dt><dd><code>outputs/pick_place-expert/</code> · <code>outputs/pick_place-expert-doctor/</code> · <code>outputs/diagnosis.yaml</code> · <code>outputs/pick_place-teleop/</code> · <code>reflections.md</code></dd>
<dt>Graded on</dt><dd>Doctor score ≥ 90 with no errors, workspace coverage ≥ 0.8, three planted problems found</dd>
</dl>

## What you will be able to do

1. **Record** demonstrations with a scripted expert and by teleoperation, and **explain** how the two differ.
2. **Read** a LeRobotDataset v3 at the level of its files: which rows a policy samples, and from where.
3. **Measure** a dataset's workspace coverage and strategy consistency, and **explain** why a policy that
   averages contradictory demonstrations follows none of them.
4. **Trim** idle frames and **filter** failed or odd episodes, and say what each problem would cost a policy.
5. **Diagnose** a dataset with three planted problems using the dataset doctor, and **explain** each one.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Demonstrations from the expert](01-demonstrations-from-the-expert.md) | `outputs/pick_place-expert/` |
| 2 | [Inside a LeRobotDataset](02-inside-a-lerobotdataset.md) | how a policy samples frames and chunks |
| 3 | [Demonstrations by hand](03-demonstrations-by-hand.md) | `outputs/pick_place-teleop/` |
| 4 | [Coverage and consistency](04-coverage-and-consistency.md) | your dataset's coverage |
| 5 | [Trim and filter](05-trim-and-filter.md) | a cleaner teleoperated dataset |
| 6 | [What the doctor checks](06-what-the-doctor-checks.md) | `outputs/pick_place-expert-doctor/` |
| 7 | [Find the planted problems](07-find-the-planted-problems.md) | `outputs/diagnosis.yaml`, `reflections.md` |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p2_demonstrations/` in your copy of
the repository, and writes into its `outputs/` folder; your written answers go in `reflections.md` beside it.
Git ignores both.

```bash
cd projects/p2_demonstrations
mkdir -p outputs
```

## Two words you will meet everywhere

A **demonstration** (or **episode**) is one recorded attempt at a task: the camera images, the arm's joint
positions and the commands sent, frame by frame, from the start to success. **Behaviour cloning** is training
a policy to copy those commands from those observations. Everything in this project follows from one fact
about behaviour cloning: the policy copies what is in the data, including what you did not mean to show it.

## How P2 is graded

P2 grades no policy: you will train your first one in P3, on the dataset you make here. Grades are
cumulative: Merit needs Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | 100 expert episodes of `pick_place` | `outputs/pick_place-expert/` |
| | Dataset doctor score ≥ 90 / 100, with no error-level findings, and its report handed in | `benchtop data check`, `outputs/pick_place-expert-doctor/doctor-report.json` |
| | Workspace coverage ≥ 0.8: the cube starts in at least 8 of the 9 cells of the doctor's coverage grid | chapter 4 |
| | The three planted problems of the exam dataset named, and nothing else | `outputs/diagnosis.yaml` |
| Merit | Pass, plus at least 10 successful teleoperated episodes with no error-level findings | `outputs/pick_place-teleop/` |
| | A reflection comparing the two datasets (≥ 100&nbsp;words) | `reflections.md`, section `consistency` |
| Distinction | Merit, plus a doctor score ≥ 90 on your teleoperated dataset | `benchtop data check` |
| | No teleoperated episode that D4 names as idle (more than 1&nbsp;s still at the start or end, or never moving): trimmed or recorded away | chapter 5 |
| | A reflection on what each planted problem would cost a policy (≥ 150&nbsp;words) | `reflections.md`, section `costs` |

How the objectives are assessed: recording (1) through the two datasets; coverage (3) as a Pass bar and
consistency (3) in the `consistency` reflection; the diagnosis (5) as a Pass bar and its explanation in
the `costs` reflection, which also asks how you would fix each problem (trim, filter or re-record: 4).
Distinction's idle-free teleoperated dataset is where you apply trimming (4), or record cleanly instead.
Reading a dataset's files (2) is taught and practised in chapters 2 and 5 but not graded on its own.

The exact rules are in [`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p2_demonstrations/rubric.yaml).
The Pass bars on the expert dataset are calibrated, not provisional: the scripted expert's own 100 episodes
score 100 with full coverage, and the first 3 of them, the known-bad case the coverage bar rejects, cover
only 2 of the 9 cells
([`thresholds.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/thresholds.json)).

## Further reading

- [Coverage and consistency](../../concepts/coverage-and-consistency.md) and
  [Averaging contradictory demonstrations](../../concepts/averaging-demonstrations.md), the two concept primers
  this project adds, and [LeRobotDataset v3](../../concepts/lerobot-dataset.md) from P0.
- [Dataset doctor checks](../../reference/dataset-doctor.md), the reference for D1–D17 and the score.
- [Record demonstrations](../../guides/demonstrations.md) and [Teleoperate the arm](../../guides/teleop.md),
  the guides behind `benchtop demo` and `benchtop teleop`.
- Mandlekar et al., [*What Matters in Learning from Offline Human Demonstrations for Robot
  Manipulation*](https://arxiv.org/abs/2108.03298) (2021): how the quality and the source of demonstrations
  change what a policy learns.
- The [Hugging Face Robotics Course](https://huggingface.co/learn/robotics-course/unit0/1), on imitation
  learning and datasets.
