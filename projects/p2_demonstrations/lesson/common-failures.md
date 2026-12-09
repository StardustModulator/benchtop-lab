---
title: "P2 · Common failures"
description: What goes wrong in P2 (recording, resuming, teleoperating pick-and-place, editing datasets, measuring coverage and planting problems), why, and the command that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. Every one of them happened while this
lesson was being written; the messages are copied from those runs.
{ .lead }

## "The settings differ from the ones … was recorded with" { #the-settings-differ }

You ran `benchtop demo` (or `benchtop teleop`) into a folder that already holds a recording, with different
options:

```text
✕ The settings differ from the ones outputs/pick_place-expert was recorded with (cameras: [] then, ["front", "wrist"] now).
  every episode of a dataset is recorded the same way, so a resume keeps the settings (a different software version counts as a different setting).
  Next: run the same command as before (with the same Benchtop Lab version), or record into a new folder.
```

**Cause.** A recording into an existing folder *resumes* it, and every episode of a dataset must be recorded
the same way. Here the first run used `--cameras none` and the second left it out, so it asked for the
default cameras.

**Fix.** Repeat the original command exactly (it resumes, or does nothing if the dataset is complete:
`Resuming: 100 episodes saved, 100 seeds tried.`), or give a new `--out` folder.

## The recording stops with exit status 137 { #exit-status-137 }

A recording with cameras ends without a summary line, and `echo $?` prints `137`.

**Cause.** The operating system's out-of-memory killer stopped the process: rendering two cameras and
holding their frames until the next checkpoint needs several hundred megabytes, and the machine ran out
(other programs, a browser, a training run). This happened twice while recording this lesson's reference
teleoperation on a shared machine.

**Fix.** P2 needs no cameras: record with `--cameras none`, as the lesson does. If you do record cameras, close
other programs, and add `--checkpoint-every 1` so that a kill loses at most the episode in progress; rerunning
the same command resumes.

## The jaws close beside the cube, or it slips out { #the-jaws-miss-the-cube }

In `benchtop teleop pick_place`, the gripper reaches the cube (the stage line shows `reach`) but never
`grasp`, or the cube squirts sideways as the jaws close.

**Cause.** The jaws met the cube on an edge or a corner. The cube is turned at a random angle every episode,
and a few degrees of misalignment is enough. In the reference run, three of four failed attempts were this.

**Fix.** Tilt the tip down first (T), then roll the wrist (Q/E) until the jaws are square to two faces of the
cube, *before* going down. If an attempt is lost, press Backspace and take the next seed rather than holding
still: a long pause is a D4 warning in the saved episode.

## "These problems cannot be planted together" { #cannot-be-planted-together }

```text
✕ These problems cannot be planted together.
  lagging-actions is reported in every episode, but idle-start leaves some too short or too still to judge; plant them separately
  Next: Name each problem once, then plant clashing ones in separate datasets; see the problems with: benchtop data broken --list
```

**Cause.** Some problems hide others: a problem planted in every episode (`lagging-actions`,
`flipped-gripper`, `recalibrated-arm`) is measured on movement, and `idle-start` removes some of it.
`benchtop data broken` refuses a combination the doctor could not see whole, rather than write a dataset whose
answer key would be wrong.

**Fix.** Plant the clashing problems in separate datasets, as the message says.

## "The dataset folder … already exists and is not empty" { #folder-already-exists }

```text
✕ The dataset folder outputs/practice already exists and is not empty.
  a dataset (or other files) is already there; a new recording never overwrites one.
  Next: resume it with the same settings, choose another folder, or delete outputs/practice first.
```

**Cause.** `benchtop data broken` writes a new dataset, and never overwrites one. The message is shared with
the recording commands: "resume it with the same settings" does not apply here, since a practice dataset
cannot be resumed.

**Fix.** Choose another `--out`, or delete the old practice folder first (`rm -r outputs/practice`).

## D11 only reports "info" after editing a dataset { #d11-only-info-after-editing }

After `lerobot-edit-dataset`, the doctor's first lines no longer say which task region D11 judges, D11 reports
`• info  D11 · Where the cube starts` instead of passing or warning, and `outputs/coverage.py` stops with:

```text
outputs/pick_place-teleop-filtered has no recorded region: record it with benchtop demo or benchtop teleop
```

**Cause.** `lerobot-edit-dataset` writes a standard LeRobot dataset and does not copy Benchtop's recording
log, `meta/benchtop/recording.json`, which names the task and its training region. Without the region the
doctor can describe where objects started, but not judge whether they covered it.

**Fix.** Hand in the original recording, not the edited copy. To check an edited copy anyway, copy the log
across (`mkdir -p NEW/meta/benchtop && cp OLD/meta/benchtop/recording.json NEW/meta/benchtop/`): its task and
region still apply, although its episode list now describes the original.

## A score above 90 with serious problems in it { #a-passing-score-with-problems }

The practice dataset of chapter 7 scores 95 with three planted problems, among them every episode
starting from the same layout.

**Cause.** The score weighs problems by how many episodes they touch and by how much each check matters;
a dataset-wide warning, which names no episodes, costs only a fifth of one check's share. The score
underweights problems of the whole dataset (chapter 6).

**Fix.** Read every finding before you train, not just the score. The score is a gate, the findings are the
diagnosis.
