---
title: "P7 · 3. When the doctor is silent"
description: Probe what the dataset doctor does not check (episode timing, joint speeds, how the cube is grasped, what an input follows) by comparing your six cases with each other, and turn each outlier into a diagnosis with a second, independent observation.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P7 · Chapter 3
{ .eyebrow }

# When the doctor is silent

A clean bill of health from the doctor rules out the faults it checks for, nothing more. For the rest you
write **probes**: small measurements of your own, each aimed at one hypothesis. Because your six cases were
recorded by the same expert on the same task, each is a control for the others.
{ .lead }

## Three questions the doctor does not ask

Each of the doctor-silent faults in the files changes something a careful person would notice, if they
thought to look:

| Question | Why it matters | Probe |
| --- | --- | --- |
| Does the motion take as long as the arm needs? | A policy runs at the frame rate it was told; if the metadata lie about it, every learned motion plays at the wrong speed | frames and seconds per episode; the fastest joint speed |
| Does the expert always do the task the same way? | Two ways of grasping the cube, mixed, give a regression policy two answers to average (P5) | how far the wrist has rolled when the gripper closes |
| Does any input give the answer away? | An input that follows the action while recording, and something else at deployment, is a shortcut the policy will take | how much each input moves during an episode |

## Run the probes

`lesson/code/probes.py` reads every case's dataset with the doctor's own reader and prints one row per case.
It changes no file. Read it before you run it: each probe is a few lines of NumPy, and a fault the table
does not cover needs a probe of your own, written the same way.

| Column | What it measures |
| --- | --- |
| frames, seconds | median frames in an episode, and the same in seconds at the frame rate in `meta/info.json` |
| peak speed | 99th percentile of the fastest arm joint's speed, °/s, at that frame rate |
| wide grasps | % of episodes whose `wrist_roll.pos` is beyond ±60° when the gripper starts to close |
| tracker travel | how far the `tracker.*` reading moves during an episode (median over episodes), mm |

!!! question "Predict"

    Before you run it: which column do you expect to single out a case whose metadata say 30 frames a second
    while every other frame was dropped? Which one a case where half the episodes grip the cube by its other
    pair of faces? What should `tracker travel` be in a case recorded with the leader arm parked out of view?

**Run.**

```bash
uv run python lesson/code/probes.py outputs/cases
```

<!-- benchtop:output reference/probes-seed0.txt -->
```text
case     episodes  frames  seconds  peak speed  wide grasps  tracker travel
                   median   median         °/s            %              mm
case-1         50     260      8.7          88            2             218
case-2         50     130      4.3         172            2               0
case-3         50     260      8.7         131           40               0
case-4         50     260      8.7          88            2               0
case-5         50     260      8.7          85            2               0
case-6         50     260      8.7          91            6               0
```

**Explain.** Read the table one column at a time and look for the row that breaks the pattern:

- **case-2** takes 130 frames where the others take 260, so 4.3 seconds instead of 8.7 at the stated 30 frames
  a second, and its fastest joint moves at 172°/s, about twice the others' 85–91°/s. The same expert doing
  the same task does not suddenly move twice as fast. The motions are complete (every episode succeeds) but
  each took half as many frames: the recorder kept every other frame, at 15 frames a second, while the
  metadata say 30. Diagnosis: **the frame rate in the metadata is wrong** (`wrong-fps`). A policy trained on
  it learns targets that move twice as far per step as the deployed arm, run at 30, can follow.
- **case-3** has 40&nbsp;% wide grasps where the others have 2–6&nbsp;%. The cube can be gripped by either
  pair of opposite faces; the expert picks the pair that needs the smaller wrist roll, so its roll stays
  within about ±50°. In case-3, many episodes roll a quarter turn further, through the wider angles: a second
  strategy. Its higher peak speed (131°/s) is the wrist making that extra turn: split by joint, case-3's
  fastest joint is `wrist_roll`. Diagnosis: **two strategies mixed** (`mixed-strategies`). P5 showed what a
  regression policy does with two right answers: it tends to average them, and halfway between two grasps a
  quarter turn apart is a grasp at 45° to both pairs of faces, which holds neither.
- **case-1**'s tracker moves 218&nbsp;mm in a median episode; every other case's tracker never moves. In the
  other cases the tracker reads the leader arm parked at its home pose, as it will at deployment, when
  nobody holds the leader. In case-1 it followed the leader while the demonstrations were recorded, so it
  carries the answer: where the gripper is being sent. A policy will learn to read the tracker instead of the
  cube, and at deployment the tracker sits still. Diagnosis: **a cue present only while recording**
  (`leader-in-view`). The doctor hinted at it too: case-1 was the only case with a finding about where the
  tracker *starts*, because only its tracker starts in different places.

A small share of wide grasps (2–6&nbsp;%) is normal, not a fault: when the box stands right beside the cube,
the scripted expert grips across the cube on purpose, so its open jaws do not hit the box's wall. Comparison
is what makes 40&nbsp;% stand out.

## Confirm with a second observation

One probe is a lead; a diagnosis needs a second observation that the fault predicts and the alternatives do
not. For the worked example:

- `wrong-fps`: if frames were dropped, the timestamps step by exactly 1/30&nbsp;s (the metadata's claim) while
  the joints move twice as far between frames as in the other cases. Plot `shoulder_pan.pos` of one episode
  from case-2 and one from case-4 against the frame index: the same shape, half as long. A *slow* recording
  (a lower true frame rate that the metadata state honestly) would not give the same shape at half the length
  in frames.
- `mixed-strategies`: plot the histogram of the wrist roll at the grasp for case-3. Two humps a quarter turn
  apart, not one wide one. Every episode still succeeds, so the success labels cannot reveal it.
- `leader-in-view`: compare the tracker with the gripper's commanded position. The tracker reading of case-1
  follows where the action sends the gripper, frame by frame, not where the cube is. At deployment it will
  read the parked leader, like the other five cases do throughout.

Write both observations, with their numbers, in the `evidence` field of each case.

## The faults that are not in this example

Seed&nbsp;0 does not contain `idle-start`, `flipped-gripper` or `camera-moved`. If your seed does:

- `idle-start`: each episode opens with the arm standing still for 1.5–3&nbsp;s. The doctor's D4 reports idle
  frames; the episodes are also longer than the others' without being slower.
- `flipped-gripper`: the gripper reads and is commanded 100 when closed and 0 when open, the reverse of the
  SO-101 convention (0 closed, 100 open). The doctor's D5 checks units and ranges; a plot of the gripper
  through one episode shows it rising, not falling, as the jaws close on the cube.
- `camera-moved` (only with `--vision`): the dataset is fine, and its policy sees pictures. It is the only case
  filmed by a camera, so the diagnosis is the easy part; what you have to work out is how to make a policy
  that still works when the camera has been knocked (chapter&nbsp;4).

## You keep

- The probe table of your cases, and for every case a diagnosis in your sheet with two pieces of evidence.
