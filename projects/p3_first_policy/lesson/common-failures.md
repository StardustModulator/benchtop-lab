---
title: "P3 · Common failures"
description: What goes wrong in P3 (training runs killed or slowed by a busy machine, grades that cannot be computed, and policies that jitter or miss the cube), why, and what to do.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. The ones marked *seen while writing this
lesson* happened on the reference machine (8 cores, 16&nbsp;GB, shared with other jobs; the measurements are
in [`baselines/calibration/p3-lesson.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-lesson.json)); the policy failures come from the measured runs in `baselines/calibration/`.
{ .lead }

## Training

### `lerobot-train` stops with exit code −9 { #lerobot-train-stops-with-exit-code-9 }

*Seen while writing this lesson.* A run that was making progress ends without a Python traceback; the
timing tool reported `lerobot-train failed (exit -9)`, and the log simply stops after a progress line.

**Cause.** Exit code −9 means the process was killed with `SIGKILL`, almost always by the operating
system's out-of-memory killer. Every data-loader worker of `lerobot-train` is a separate process holding its
own copy of the dataset index: on the reference machine each took about 580&nbsp;MB, so a run with the
default 4 workers used close to 3&nbsp;GB, and two runs plus a grade at once exhausted 16&nbsp;GB.

**Fix.** Run one training at a time, close other heavy programs, and pass `--num_workers=2` (or 1) to
`lerobot-train`; this dataset is small and fast to load, so fewer workers cost little. Start the run again:
a killed run leaves no usable checkpoint before its first save.

### Training is much slower than the estimate { #training-is-much-slower-than-the-estimate }

*Seen while writing this lesson.* ACT's progress bar crawled at 1.3–1.6 seconds per step (a 3-hour
estimate) while other jobs kept the machine busy (load average above 20 on 8 cores); restarted with
`OMP_NUM_THREADS=1`, the same run took about 0.3 seconds per step.

**Cause.** torch splits each step's matrix operations across `OMP_NUM_THREADS` threads and waits for the
slowest. On a busy machine at least one thread is usually waiting for a core, so every step waits too. Small
networks gain little from many threads even on an idle machine.

**Fix.** Set `OMP_NUM_THREADS` to 1 or 2 for P3's policies (the commands in chapters 2 and 5 do), and
avoid running other heavy jobs at the same time. Check the load with `uptime`: a load average above your
number of cores means contention.

### `Output directory … already exists and resume is False` { #output-directory-already-exists }

*From LeRobot's source (`lerobot/configs/train.py`); not run here.* A second `lerobot-train` with the same
`--output_dir`, for example to retrain after changing a flag or a scaling run you restart, stops at once
with `FileExistsError`.

**Cause.** LeRobot refuses to write a new run over an existing folder unless it is resuming that run.

**Fix.** Give the new run its own folder (`--output_dir=outputs/train/mlp-2`), or delete the old one if you
are sure you do not need it. To continue an interrupted run instead, pass `--resume=true` with
`--config_path=<output_dir>/checkpoints/last/pretrained_model/train_config.json`.

### ACT ignores where the cube is

*From LeRobot's defaults; not measured here.* ACT trains without errors, but grades far below the MLP and
its arm would be expected to reach for the wrong place, as if the cube's position did not matter.

**Likely cause.** LeRobot's ACT configuration normalises `STATE`, `VISUAL` and `ACTION` features but not
`ENV` features, so `observation.environment_state` (the object poses) reaches the network raw. Its inputs
then have unrelated scales: the cube's position varies by a few centimetres (standard deviations of 0.03 to
0.10 in metres) while a quaternion component such as `cube.qz` spans most of −1 to 1 (standard deviation
0.70), next to joints in units of standard deviations. The small position signals are the ones that say
where the cube is, and they are the easiest for the network to ignore.

**Fix.** Pass the `--policy.normalization_mapping` flag of [chapter 5](05-action-chunking-and-act.md),
which adds `"ENV": "MEAN_STD"`. The setting is saved in the checkpoint, so retrain; changing it at grading
time is not possible.

## Grading

### `policy act was not graded` { #policy-act-was-not-graded }

*Seen while writing this lesson.* The Pass row of the criteria table is `✕ not met`, with the detail
``policy `act` was not graded``, even though the MLP alone would clear the bar.

**Cause.** Pass is measured on the better of *two* policies, so both must be graded in the same run. Grading
one policy, as the practice runs of chapter 3 do, leaves the criterion unmeasured.

**Fix.** Name both policies: `--policy mlp=… --policy act=…` (chapter 8). The same applies to
``the comparison needs `act` graded in the same run (--policy NAME=PATH)``, the Merit criterion that compares them.

### `suite nominal was not run` { #suite-nominal-was-not-run }

*Seen while writing this lesson.* A practice grade (`--suites practice`) reports every exam criterion as not
met and the grade as `✕ Fail (practice run, not official)`. The two scaling checks read
`not measured: a practice run measures no checks; grade without --suites or --episodes to measure them`.

**Cause.** Practice runs grade only the 30 `val` seeds of the `practice` suite; the exam suite `nominal`,
which Pass is measured on, did not run. That is the point of practice runs.

**Fix.** Nothing to fix while you iterate: read the success count and interval of `practice`. Grade the
exam once, with both policies, when you are done.

### `not measured: outputs/scaling.json does not exist`

**Cause.** The grader measures the two Merit checks of the scaling experiment, `scaling_sizes` and
`scaling_predicted`, from `outputs/scaling.json`, which the scaling script writes (chapter 7). It does not
exist until the script has run.

**Fix.** Run `uv run python starter/scaling.py` in the project folder
([chapter 7](07-scaling-experiment.md#run-it)), then grade again.

### `scaling_sizes` or `scaling_predicted` counts fewer sizes than you ran

**Cause.** The grader counts a size only when the files bear it out: its practice grade in `outputs/scaling/`
graded that size's checkpoint with all 30 practice seeds, and the checkpoint was trained with chapter 2's
recipe (`benchtop_mlp`, 20,000 steps in batches of 256) on a dataset with that many demonstrations.
A prediction counts only when it was in `reflections.md` before the grade ran and still says the same number. The table under *Measured from your hand-in* names the sizes that counted; the
usual causes are a deleted `outputs/scaling/` folder, a size re-graded with `--episodes`, or a prediction
edited after the run.

**Fix.** Keep `outputs/scaling/` until you have graded, and leave `scaling_prediction` as it was. To redo a
size, delete its `demos-N`, `mlp-N` and `grade-N` folders and run the script again; it asks for nothing
else.

### The scaling script stops with `exists but holds no finished checkpoint`

**Cause.** A training run was interrupted, and `lerobot-train` will not write into a folder that already
exists. The same happens to a recording: `exists but is not a dataset of N demonstrations`, and to a
finished checkpoint trained with another recipe or on another dataset: `cannot be reused for N
demonstrations`, checked before its grade so that no time goes into a size that would not count.

**Fix.** Delete the folder the message names (it says how) and run the script again: finished sizes are
kept.

## Policy failures in the report

These are the [failure categories](../../concepts/failure-taxonomy.md) P3's measured runs produced most
often, what they usually mean here and the chapter that addresses them.

| Category | What you see | Usual cause in P3 | See |
| --- | --- | --- | --- |
| `jitter` | The arm shakes near the cube or the box | Compounding error: the policy is off the demonstrations' path, its predictions disagree; most common with clean demonstrations (72 of 100 exam episodes) | [Chapter 4](04-compounding-error.md) |
| `missed_grasp` | The gripper closes beside the cube or on air | A precision error at the end of the reach; the reference MLP's most common failure (19 of 100) | [Chapter 4](04-compounding-error.md) |
| `dropped_in_transport` | The cube falls on the way to the box | A grasp held off-centre or too loosely to survive the swing to the box | [Chapter 3](03-grade-and-read-the-report.md) |
| `timeout_hesitation` | The arm stops moving and the episode runs out | Re-planning too often (ACT re-planning every 10 frames, or every frame with temporal ensembling: 11 of 30 each) or a state with no clear demonstration | [Chapter 5](05-action-chunking-and-act.md) |

A failure category is a symptom, not a diagnosis: watch the failure videos in your report card before you
decide what to change.
