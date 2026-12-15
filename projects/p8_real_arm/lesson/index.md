---
title: "P8 · Real arm capstone"
description: Take a policy from simulation to a real SO-101. Check the calibration, drive the sim twin with your leader arm, record and train on real demonstrations, deploy with lerobot-rollout and measure it honestly on the grid mat.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P8 · Hardware path (optional)
{ .eyebrow }

# Real arm capstone

Everything so far ran in a simulator, where a policy can be tested on a hundred fresh starts in minutes and a
bad grasp costs nothing. In this project the same pipeline meets a real SO-101: two arms that disagree by a few
degrees, a camera that is not where the simulator's is, light that changes through the day, and trials you run
by hand, one at a time. You will end with a real policy, an honest measurement of how well it works, and a
comparison with its twin in simulation.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>15–25&nbsp;hours of your attention over several sessions (estimate, provisional: nobody has run P8 on a real arm yet), plus about 4&nbsp;hours of GPU training per policy (provisional)</dd>
<dt>Compute</dt><dd>A laptop for recording and running the policy; a GPU for training (a free Kaggle or Colab notebook works)</dd>
<dt>Hardware</dt><dd>An SO-101 leader and follower (Feetech STS3215), a front USB camera, a wrist camera if you have one, a 3&nbsp;cm cube, a small open box, the printed grid mat and a desk lamp</dd>
<dt>Prerequisites</dt><dd>P3 (training and grading a policy) and P4 (a policy that sees); P2 helps with recording. Both arms assembled with their motors set up (LeRobot's SO-101 guide), which the time above does not include</dd>
<dt>You hand in</dt><dd>outputs/ (calibration check, real dataset and its doctor report, real evaluation with videos, for Distinction the sim twin) · checks.json · reflections.md</dd>
<dt>Graded on</dt><dd>Calibration below 3°, a dataset the doctor passes, at least 13 of 20 filmed real trials; a zone map; a sim-versus-real comparison</dd>
</dl>

## What you will be able to do

1. **Verify** that a leader and a follower agree to within 3° on every joint, and **explain** why an offset
   both arms share needs a different test.
2. **Record** demonstrations on a real arm that the dataset doctor passes, spread evenly over the nine zones
   of
   the mat.
3. **Deploy** a trained policy with `lerobot-rollout`, slowly first, with the power plug as your emergency stop.
4. **Measure** a real policy on 20 planned trials and **report** its success rate with a 95% interval and a
   map of where it fails.
5. **Compare** the same recipe in simulation and on your bench, and **name** the differences that explain
   the gap.

## Before you start

Read the three hardware guides once, end to end; the chapters link back to them where they matter.

- [Safety with a real arm](../../guides/real-arm-safety.md): the power plug is the emergency stop, pinch
  points, and the order in which to trust a policy.
- [Print and lay out the grid mat](../../guides/grid-mat.md): the 3 × 3 zones every trial is placed on.
- [Cameras and lighting](../../guides/camera-and-lighting.md): where the front camera goes and how to keep the
  light constant.

!!! warning "This project moves a real arm"

    The SO-101 is small, but its motors can pinch a finger and knock a camera off the desk. Nothing in Benchtop
    Lab moves the arm unless you add `--allow-motion`; the LeRobot commands in chapters 3, 5 and 6 do move it.
    Keep a hand on the follower's power plug whenever a policy runs.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Calibrate and check](01-calibrate-and-check.md) | `outputs/calib-check/`: both arms within 3° |
| 2 | [The sim twin](02-the-sim-twin.md) | `outputs/sim-twin-dataset/`: demonstrations recorded in simulation with your leader |
| 3 | [Record real demonstrations](03-record-real-demonstrations.md) | `outputs/real-dataset/` and the doctor's report on it |
| 4 | [Train both policies](04-train-both-policies.md) | a real policy, a sim-twin policy and its sim grade in `outputs/sim-grade/` |
| 5 | [Deploy with lerobot-rollout](05-deploy-with-lerobot-rollout.md) | one slow, supervised trial that did nothing unsafe |
| 6 | [Evaluate and hand in](06-evaluate-and-hand-in.md) | `outputs/real-eval/`, `checks.json`, `reflections.md` and your report card |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p8_real_arm/` in your copy of the
repository, and writes into its `outputs/` folder. Git ignores `outputs/`, `checks.json` and
`reflections.md`, so your data and answers stay on your machine.

```bash
cd projects/p8_real_arm
mkdir -p outputs
```

Commands that need your arms are marked **Needs your arm**, and training is marked **Needs a GPU**. They
could not be run when this lesson was written (the project has no SO-101 of its own yet), so their output is
not shown. Neither could the commands that read what they produce (the doctor on your datasets, the grade of
your twin's policy, the final `benchtop grade .`); each says so. Every output these pages *show* comes from a
real run, copied from the files in the project's `reference/` folder.

## How P8 is graded

A grader cannot run your arm, so P8 is graded from evidence you produce: report files written by Benchtop's
tools, a dataset, and a video of every trial. `benchtop grade .` reads them and writes your report card.
Grades are cumulative: Merit needs Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | A calibration check of your real arms in which every joint passes, the largest arm-joint offset below 3° | `outputs/calib-check/calib-check.json` |
| | At least 50 real demonstrations, with no error from the dataset doctor | `outputs/real-dataset/` and its doctor report |
| | The evaluated follower is the one you checked, with the same calibration file | the calibration report and `outputs/real-eval/real-eval.json` |
| | A complete real evaluation of at least 20 trials whose 95% lower bound is at least 40% (13 of 20 successes) | `outputs/real-eval/real-eval.json` |
| | A video file of its own for every trial, at least 20 | the paths in that log, inside your hand-in |
| Merit | Pass, plus the zone map, with all 9 zones tested | `outputs/real-eval/zone-heatmap.svg` |
| | What the map says and what you would do about it (≥ 150&nbsp;words) | `reflections.md`, section `zones` |
| Distinction | Merit, plus the sim twin: its dataset, and the same recipe trained on it and graded on all of P4's `nominal` suite | `outputs/sim-twin-dataset/`, `outputs/sim-grade/results.json` |
| | Sim against real, with the evidence for the gap (≥ 250&nbsp;words) | `reflections.md`, section `sim_vs_real` |

The bars come from the project plan, except the 50 demonstrations, which
[ADR-063](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/DECISIONS.md) adds (chapter 3
records 54, six per zone), and three rules of
[ADR-065](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/DECISIONS.md): the evaluated
follower must be the checked one, each trial's video must be a file of its own inside your hand-in, and the
sim grade must be the full `nominal` suite. None has been measured on a real arm yet, so all are *provisional*. Why 13 of
20, and not 8 (40% of 20)? Because the bar is on the **lower bound** of the 95% Wilson interval, the bottom
of the range the true success rate probably lies in, not on the success rate itself: on 20 trials,
13 successes give a lower bound of 43%, 12 give 39% (chapter 6 explains the interval).

!!! note "How the grader reads your files"

    P8's checker measures every number from the files themselves: it re-validates the calibration report
    and judges it at the default thresholds, checks that the evaluated follower is the one you checked, with
    the same calibration file, runs the dataset doctor again, recomputes the evaluation's numbers from
    `real-eval.json` (a `checks.json` you wrote is ignored), counts a video only when it is a non-empty file
    inside your hand-in that no other trial names, and accepts as the sim grade only the full `nominal`
    grade of a trained checkpoint. It cannot tell which data that checkpoint learnt from, or whether a video
    shows the trial its log describes: your instructor checks those against your training output and your
    videos. The report card says where each number came from, or what to run to produce it.

## Further reading

- The [calibration check](../../reference/calib-check.md) and [real evaluation](../../reference/real-eval.md)
  references: every option, file and number of the two Benchtop tools this project uses.
- LeRobot's [SO-101 guide](https://huggingface.co/docs/lerobot/so101) (assembly, motor set-up and
  calibration) and [imitation learning on real robots](https://huggingface.co/docs/lerobot/il_robots)
  (recording, training and running a policy).
- Tony Z. Zhao and others, [Learning Fine-Grained Bimanual Manipulation with Low-Cost
  Hardware](https://arxiv.org/abs/2304.13705) (2023): ACT, the policy you train here, introduced on cheap
  arms much like the SO-101.
- Wenshuai Zhao, Jorge Peña Queralta and Tomi Westerlund, [Sim-to-Real Transfer in Deep Reinforcement Learning
  for Robotics: a Survey](https://arxiv.org/abs/2009.13303) (2020): the gap chapter 6 asks you to measure.
