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
  it learns every motion twice as fast as the expert made it; how much that costs a trained policy at
  deployment has not been measured yet (provisional).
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

### `wrong-fps`: one cause for both odd numbers

One hypothesis should explain *both* of case-2's odd numbers at once. Suppose the true rate was 15 frames a
second: then its 130 frames last 130 / 15 ≈ 8.7&nbsp;s, exactly the other cases' episode length, and its peak
speed becomes 172 / 2 = 86°/s, inside the others' 85–91°/s. Nothing else on the list of faults makes the
episodes shorter and the joints faster by the same factor of two. (Idle starts make episodes *longer*; a
calibration offset changes no speed.)

### `mixed-strategies`: which episodes grasp wide

If the wide grasps came from where the cube happened to lie, they would fall on random episodes; a second
habit would follow the recording.

!!! question "Predict"

    Which episodes of case-3 do you expect to grasp wide: a random-looking set, the first or last half of the
    recording, or some other pattern?

**Run.** One row per episode of one case:

```bash
uv run python lesson/code/probes.py --episodes outputs/cases/case-3
```

<!-- benchtop:output reference/probes-seed0-case-3-episodes.txt -->
```text
episode frames grasp roll °  wide
      0    260          -43
      1    260           89  yes
      2    260            0
      3    260          106  yes
⋮
wide grasps: 20 of 50 episodes: 1, 3, 7, 9, 11, 13, 15, 17, 19, 21, 25, 27, 29, 31, 35, 37, 39, 41, 47, 49
```

**Explain.** Every wide grasp is on an odd-numbered episode, and most odd episodes have one: the expert
switched habit every other demonstration, which no cube position explains. (An odd episode without a wide
grasp is one where the other pair of faces happened to need less than 60° of roll.) The same listing for
case-4 finds one wide grasp in 50, episode 48 at 68°: the expert gripping across beside the box.

<!-- benchtop:output reference/probes-seed0-case-4-episodes.txt -->
```text
     48    260           68  yes
wide grasps: 1 of 50 episodes: 48
```

### `leader-in-view`: what the tracker follows

Compare the tracker with the gripper's commanded position. If the tracker followed the leader, its reading
moves with where the action sends the gripper, frame by frame, not with where the cube is; in the other five
cases it stays at the parked position throughout, as it will at deployment.

Write both observations, with their numbers, in the `evidence` field of each case.

## The faults that are not in this example

Seed&nbsp;0 does not contain `idle-start`, `flipped-gripper` or `camera-moved`. The first two live in the
files, and the doctor has a check aimed at each (chapter&nbsp;2): read its warning the way chapter&nbsp;2
reads D6 and D16, then find your own second observation. The third is different:

- `camera-moved` (only with `--vision`): the dataset is fine, and its policy sees pictures. It is the only case
  filmed by a camera, so the diagnosis is the easy part; what you have to work out is how to make a policy
  that still works when the camera has been knocked (chapter&nbsp;4).

## You keep

- The probe table of your cases, and for every case a diagnosis in your sheet with two pieces of evidence.
