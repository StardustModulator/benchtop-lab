---
title: "P8 · 6. Evaluate and hand in"
description: Run twenty planned, filmed trials of your real policy on the grid mat with benchtop real eval, read the success rate as an interval and the zone map as evidence, compare it with the twin, and hand everything in.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Chapter 6
{ .eyebrow }

# Evaluate and hand in

One good video of a real robot proves that it can succeed once. This chapter measures how often it does:
twenty trials, placed by a plan drawn before the first one, each filmed, each ending in a recorded outcome, and a
success rate reported with the range it could really be.
{ .lead }

## How many successes is enough?

P8's Pass bar is a **lower bound of at least 40%** on the 95% Wilson interval of 20 trials. The
**Wilson interval** is a range that contains the true success rate in about 95% of evaluations like yours; its
lower end is what the grade compares, so a lucky short run cannot pass.

!!! question "Predict"

    How many of the 20 trials must succeed for the lower bound to reach 40%? And with 15 of 20, a 75%
    success rate, how wide is the range the true rate could lie in?

**Run.** The script is [`lesson/code/wilson_20.py`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p8_real_arm/lesson/code/wilson_20.py):

```bash
uv run python lesson/code/wilson_20.py
```

```text
--8<-- "projects/p8_real_arm/reference/wilson-20.txt"
```

**Explain.** It takes 13 successes: 12 of 20 is a 60% success rate, but the interval reaches down to 38.7%,
so the data cannot rule out a policy that fails more often than it succeeds. And 15 of 20 means "somewhere
between about half and nine in ten", a 36-point range. Twenty real trials are enough to tell a working policy
from a broken one, not to tell 70% from 80%. Report the interval every time you report the rate.

## Run the evaluation

`benchtop real eval` plans the trials, tells you where to put the cube, and records what happened. It never
reads or moves the arm: in a second terminal you run chapter 5's `lerobot-rollout` command once per trial.
The [real evaluation reference](../../reference/real-eval.md) shows a whole session and every option.

**Needs your arm.**

```bash
uv run benchtop real eval --task "pick_place: red cube into the box" \
  --policy outputs/train/real-act/checkpoints/last/pretrained_model \
  --calib-check outputs/calib-check/calib-check.json \
  --checks checks.json --out outputs/real-eval
```

For each trial the logger names a zone; follow its five reset steps, start your phone's video, run the
policy, and answer: `s` or `f`, a failure category, a note, the video's path. Then copy the video to that
path (the suggestion is `videos/trial-01.mp4` and so on, inside `outputs/real-eval/`). Keep every video
inside the project folder, one file per trial: the grader counts only those. The plan gives each of
the nine zones two trials and two zones a third, in an order drawn from `--seed` (keep the default); do not
reorder it, and do not repeat a trial that went badly. Judge each outcome as chapter 5 says, when the run's
60&nbsp;s are up. A trial you stopped by pulling the plug is a *Safety stop* failure.

`q`, Ctrl-C or closing the terminal stops after the last saved trial; continue later with
`uv run benchtop real eval --resume --checks checks.json --out outputs/real-eval`.

When the last trial is in, the logger writes `real-eval.json` (the log), `real-eval.md` (the report) and
`zone-heatmap.svg` (the map) in `outputs/real-eval/`, and the evaluation's numbers into `checks.json`, a
preview of what the grader will find. `benchtop grade` does not trust that file: P8's checker recomputes
every number from `real-eval.json` itself, which is checked against its plan when it loads.

## Read the map

<figure markdown>
  ![An example zone map from the real-evaluation reference: 15 of 20 trials succeeded; zone C3, far right, failed both of its trials; every other zone succeeded at least once.](../../reference/assets/real-eval-zone-heatmap.svg){ width="560" }
  <figcaption>What your <code>zone-heatmap.svg</code> looks like: an example from the
  <a href="../../../reference/real-eval/#the-zone-heatmap">real evaluation reference</a>, not a real run.
  Each card is a zone seen from above, robot base at the bottom, with its count and rate written on
  it.</figcaption>
</figure>

The map shows each zone's successes out of its trials, with the robot's base at the bottom. Two or three
trials per zone are far too few to rank zones against each other; read the map for *patterns*. Is a whole
row failing? One side? Compare it with the [grid mat's zone table](../../guides/grid-mat.md#where-the-zones-are-and-why-there):
your tally from chapter 3 says where your demonstrations started, and the
zone table says which zones are near the arm's base (`A2`) or at the edge of its comfortable reach (row
`C`), where a grasp is harder whatever the policy saw. Then open the videos of the failures: the category says what, the video says
why. This is the `zones` reflection (at least 150 words).

## Sim against real

Put the twin's result from chapter 4 beside the real one, each as a rate and an interval. The two were
measured differently (100 simulated exam seeds against 20 real trials, P4's random layouts against the mat's
crosses), so ask whether the intervals overlap before you call a difference real. Then go through your
difference list: the images, the box that never moves, the light, the cube's friction, the calibration, the
speed limit. Name the two you think cost the most, with evidence from your videos, doctor reports or
calibration check, and one experiment that would tell them apart. Say too whether the twin's folded start
pose (chapter 2) showed an offset both arms share: the two-arm check of chapter 1 cannot see one. This is
the `sim_vs_real` reflection (at least 250 words).

## Hand in

Write your reflections in `reflections.md` in the project folder, one section per question, headed exactly
`## zones` and `## sim_vs_real`. Then grade (not run while writing this lesson, which has no real hand-in
to grade):

```bash
uv run benchtop grade .
```

The report card lists every criterion of the rubric with what it measured; the files it reads are in the
[rubric table](index.md#how-p8-is-graded). Check before you hand in:

- `outputs/calib-check/calib-check.json` is a check of your real arms with every joint passing at the default
  thresholds (not the rehearsal of chapter 1), and its follower, with the same calibration file, is the one
  in `outputs/real-eval/real-eval.json` (start the evaluation with `--calib-check`, as above, and do not
  recalibrate in between).
- `outputs/real-dataset/` holds at least 50 episodes and `outputs/real-dataset-doctor/doctor-report.json`
  shows no error.
- `outputs/real-eval/` holds the complete log and a non-empty video file at every path it names, inside the
  project folder, one per trial.
- For Distinction: `outputs/sim-twin-dataset/` and `outputs/sim-grade/results.json`, the full `nominal`
  grade of chapter 4 (all 100 episodes of the checkpoint you trained on the twin's data, not the practice
  grade). The checker cannot tell which data a checkpoint was trained on; your instructor can, from the
  training command and its output folder.

[`starter/reflections.md`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p8_real_arm/starter/reflections.md)
is a template for `reflections.md` with both questions in it;
[`solution/reflections.md`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p8_real_arm/solution/reflections.md)
is a model answer about an example hand-in (its numbers and videos are made up, not from a real arm). Read
it for the depth an answer needs after you have written yours.

Your instructor, or you, can watch any trial's video and compare it with its recorded outcome: that is what
makes a self-reported result trustworthy.

## You keep

- `outputs/real-eval/`: the log, the report, the zone map and twenty videos.
- `checks.json` and `reflections.md`, and the report card from `benchtop grade .`.
