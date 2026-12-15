---
title: "P8 · Common failures"
description: What goes wrong while calibrating, recording, training, deploying and evaluating a policy on a real SO-101, with the likely cause and the command or change that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Reference
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its likely cause and the fix. Run every command from the project folder,
`projects/p8_real_arm/`. Nobody has run P8 on a real arm yet, so this page collects what Benchtop's tools
report and what the [hardware guides](../../guides/real-arm-safety.md) warn about; entries from real runs will
be added as learners send them.
{ .lead }

## Calibration

### The calibration check fails one joint by 4–10°

**Cause.** For that joint, one arm's calibration sweep stopped short of a mechanical stop, which moves its
0° by half the shortfall (for `wrist_roll`: the pose held at the start was not straight), or a servo horn
slipped since.

**Fix.** Recalibrate the arm you trust less, sweeping every joint firmly to both of its stops when
`lerobot-calibrate` asks, then run `benchtop real calib-check` again. The check cannot say which arm is
wrong; if recalibrating one makes it worse, recalibrate the other.

### The report says a joint "read outside the SO-101's limits"

**Cause.** That arm's calibration file no longer matches its motors (a motor was swapped, or the file belongs
to another arm with the same id).

**Fix.** Recalibrate the arm whose reading is out of range; the note names it.

### `benchtop real eval` refuses your calibration report

**Cause.** You gave it the report of chapter 1's rehearsal, which checked two simulated arms.

**Fix.** Run the check on your real arms (`--follower-port` … `--leader-id`, without `--rehearse`) and pass
that report.

## Recording

### The follower jumps when recording starts

**Cause.** LeRobot sends the leader's pose to the follower from the first frame; if the two arms start in
different poses, the follower moves to the leader's at full speed.

**Fix.** Fold both arms into the same pose before you start every recording. If it still jumps, check the
calibration: arms that read alike but stand apart (chapter 1) jump too.

### A camera does not open, or shows the wrong view

**Cause.** USB camera indexes change when cameras are unplugged or the computer restarts.

**Fix.** `uv run lerobot-find-cameras opencv`, then put the right index in `--robot.cameras`. Check the front
view again against the four corner markers ([Cameras and lighting](../../guides/camera-and-lighting.md)).

### The doctor warns that the gripper is recorded the wrong way round (D5)

**Cause.** The leader's and the follower's grippers disagree about which way is open: usually a gripper
motor or its horn mounted the other way round during assembly, so the same command closes one jaw and opens
the other. (Recalibrating does not flip a gripper's direction in LeRobot 0.7.)

**Fix.** Watch both grippers while you teleoperate: if they move in opposite directions, check the assembly
against LeRobot's SO-101 guide and remount the motor that differs, then recalibrate that arm and record
again. If both move the same way and the warning stays, read the doctor's explanation: a grasp that really
pushes outwards can trigger it too.

### The doctor finds a shifted rest pose (D17)

**Cause.** An arm was recalibrated part-way through the recording, so the episodes on each side describe the
same pose with different numbers.

**Fix.** Keep the episodes recorded with the calibration you checked and record the rest again. Do not train
one policy on both halves.

### The doctor warns about idle starts or ends (D4)

**Cause.** You waited before moving, or after letting go, while LeRobot was already recording.

**Fix.** Start moving as soon as an episode begins and press → as soon as the arm is clear of the box. Record
the worst episodes again (← while recording, or `--resume=true` with more episodes afterwards).

## Training

### *CUDA out of memory*

**Cause.** 640 × 480 images from two cameras take far more memory per sample than P4's 128 × 128.

**Fix.** Halve `--batch_size` and double `--steps`, for both policies so they keep the same recipe.

### The grader refuses the twin's policy

**Cause.** The twin was recorded with cameras that P4's rubric does not give (or without the wrist camera),
so the policy asks for images the grader does not render.

**Fix.** Record the twin with `front` and `wrist` at 128 × 128 (`benchtop teleop`'s defaults). Without a wrist
camera on the bench, grade the twin against a copy of P4's rubric with `policy_inputs: [state, front]`, and
say so in your reflection.

## Deployment and evaluation

### `lerobot-rollout` stops at once, asking for an image key

**Cause.** The camera names or sizes in `--robot.cameras` differ from those the dataset was recorded with.

**Fix.** Use exactly the recording's `--robot.cameras` value: the same names (`front`, `wrist`), widths and
heights.

### The arm reaches for the cube but misses by the same few centimetres every time

**Cause.** The calibration changed after the demonstrations were recorded, or the camera moved.

**Fix.** Run the calibration check again into a new folder (`--out outputs/calib-recheck`) and compare the
follower's calibration SHA-256 in both reports: a different hash means the file changed. Check the front
camera's view against the markers too. Fix the change, not the policy.

### It worked yesterday and fails today

**Cause.** The light changed (daylight through a window, a different lamp), and the policy learned the
colours of one lighting.

**Fix.** Record and evaluate under the same light (chapter 3's set-up). The doctor's exposure check (D14,
with `--video`) shows how much the light varied within your dataset.

### The arm stops part-way and the trial times out (Hesitation)

**Cause.** Often the speed limit: with `--robot.max_relative_target` the arm moves slower than in the
demonstrations, so the images the policy sees are ones it never saw. It can also be a start pose that differs
from the recording's.

**Fix.** Start every trial from the folded pose, and if the slow trial was safe, evaluate without the speed
limit. Keep whichever you choose for all twenty trials.

### The grade counts fewer videos than trials

**Cause.** A video was not copied to the path in the log, or was saved under another name, or it is empty,
outside the project folder (an absolute path elsewhere), or the same file as another trial's. The grader
counts each file once, and only inside your hand-in.

**Fix.** Copy each video to the path the log names (`outputs/real-eval/videos/trial-NN.mp4` by default), then
`uv run benchtop real eval --resume --checks checks.json --out outputs/real-eval` to rewrite the reports and
`checks.json`. If the log names a path outside the project folder (one you typed in full), copy the video to
`outputs/real-eval/videos/trial-NN.mp4` and change that trial's `"video"` in `real-eval.json` to
`"videos/trial-NN.mp4"`: the path is the one field of a trial you may correct by hand, since loading the log
re-checks every outcome, zone and number but not where the video lives. Give the same trial number, so
each video stays with its own trial.

### The report card says the calibration check does not match the evaluation

**Cause.** `calib_matches_eval` is 0: the follower in `outputs/real-eval/real-eval.json` has another id than
the one in `outputs/calib-check/calib-check.json`, or its calibration file is not the same file (the arm was
recalibrated between the check and the trials, or the evaluation was started with `--robot-id` and an id or
`--calibration-dir` that points at another arm's file).

**Fix.** First find out which calibration the trials ran with. If you recalibrated *after recording your
demonstrations*, the policy now runs under a calibration it was not trained with (see "misses by the same
few centimetres" above): restore the original calibration file if you still have it, and check again. Then
check the arm as it is now, with chapter 1's command:

```bash
uv run benchtop real calib-check \
  --follower-port /dev/ttyACM0 --follower-id my_follower \
  --leader-port /dev/ttyACM1 --leader-id my_leader \
  --out outputs/calib-check
```

If the trials did not run with that calibration, the evaluation has to be run again: move the old folder
aside (`mv outputs/real-eval outputs/real-eval-old`, since the logger refuses a folder that already holds a
log) and run chapter 6's command again, with `--calib-check outputs/calib-check/calib-check.json` and
`--out outputs/real-eval`. Twenty more trials take about 1½–2 hours at the bench (an estimate, provisional).

### The report card says the doctor report describes another dataset

**Cause.** `doctor_errors` is not measured because `outputs/real-dataset-doctor/doctor-report.json` counts
other episodes or frames than `outputs/real-dataset/` holds: you recorded, removed or merged episodes after
running the doctor.

**Fix.** Run the doctor again on the dataset you hand in, and read its findings again:
`uv run benchtop data check outputs/real-dataset --video --out outputs/real-dataset-doctor`.

### The report card does not count the sim grade

**Cause.** `sim_grade_nominal` is 0 when `outputs/sim-grade/results.json` is the practice grade of chapter 4
(the scripted `expert`, or `--episodes 10`), names its policy something other than `act_vision`, ran a
perturbed suite instead of `nominal`, or comes from another project's rubric.

**Fix.** Grade your twin's checkpoint on all of P4's `nominal` suite, the second command of chapter 4's
[sim grade](04-train-both-policies.md#grade-the-twin-in-simulation), with `--out outputs/sim-grade`.
