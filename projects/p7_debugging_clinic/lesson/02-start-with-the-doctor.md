---
title: "P7 · 2. Start with the doctor"
description: A method for diagnosis that tests the cheapest explanation first, then the dataset doctor on all six cases of the worked example, and how to read its calibration, lag and statistics warnings as diagnoses.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P7 · Chapter 2
{ .eyebrow }

# Start with the doctor

Training a policy takes minutes to hours; reading a dataset takes seconds. So you look at the data first,
with the cheapest tool that can rule an explanation in or out. This chapter gives you a method and runs its
first step, the dataset doctor, on every case.
{ .lead }

## A method

A **symptom** is what you can observe ("the policy misses the cube"); a **hypothesis** is a fault that would
explain it ("one joint is offset"); **evidence** is an observation that one hypothesis predicts and the others
do not. Diagnosis is choosing the next observation that splits your hypotheses best, at the lowest cost.

```mermaid
flowchart LR
    accTitle: A method for diagnosing a clinic case
    accDescr: Start from six cases and nine possible faults. Run the dataset doctor, seconds per case. If it warns, read the warning and ask which fault would produce it; if it is silent, compare the cases with probes (chapter 3). Either way, confirm with a second, independent observation, then fix at the source and check that the symptom is gone (chapter 4).
    A[Six cases,<br/>nine possible faults] --> B[Dataset doctor<br/>seconds per case]
    B -->|a warning| C[Read it: which fault<br/>would produce it?]
    B -->|silent| D[Probes: compare<br/>the cases, chapter 3]
    C --> E[Confirm with a second,<br/>independent observation]
    D --> E
    E --> F[Fix at the source,<br/>check the symptom is gone<br/>chapter 4]
```

Three habits make this work:

1. **Compare.** A number means little alone. Six cases recorded the same way by the same expert are each
   other's controls: a case that differs from the other five on one measurement is a lead.
2. **Confirm twice.** One observation can have more than one cause. Before you write a diagnosis, find a
   second observation that the fault predicts, ideally from a different tool.
3. **Write it down as you go.** The evidence field of your sheet is the record of what you saw, not a story
   written afterwards.

## Run the doctor on every case

The dataset doctor (P0, chapter&nbsp;5) runs seventeen checks, D1–D17, on a LeRobot dataset. Each case's brief
gives the command; the `--calibration-reference` file is the deployment arm's calibration fingerprint, which
lets check D17 compare the recording arm with the arm the policy will run on.

!!! question "Predict"

    Of the nine faults in chapter&nbsp;1, which ones live in the files the doctor reads, and which ones live
    in the deployment, where no dataset check can see them? Of your six cases, how many will the doctor warn
    about?

**Run.** Each case, from its own folder (a loop does all six):

```bash
for n in 1 2 3 4 5 6; do
  (cd outputs/cases/case-$n && uv run benchtop data check dataset \
     --calibration-reference dataset/meta/benchtop/calibration-reference.json)
done
```

For the worked example (seed 0), the six reports end like this:

| Case | Frames | Score | What the doctor said |
| --- | ---: | ---: | --- |
| case-1 | 12,998 | 100 | nothing wrong; one extra *info* finding: "Where the tracker starts" |
| case-2 | 6,500 | 100 | nothing wrong |
| case-3 | 12,998 | 100 | nothing wrong |
| case-4 | 12,998 | 94 | ▲ D17 · The rest pose differs from the reference arm's |
| case-5 | 12,996 | 91 | ▲ D6 · The state moves before the action |
| case-6 | 12,996 | 98 | ▲ D16 · The statistics do not match the data |

**Explain.** Three warnings, three silent cases. A score of 100 does not mean a case is clean: it means none
of the doctor's checks found a problem *of the kind it looks for*. Two of the silent cases still left a
trace in the report, which the table makes easy to see once you compare: case-2 has half as many frames as
the others for the same 50 episodes, and case-1 is the only case with a finding about where the tracker
starts. Keep both as leads for chapter&nbsp;3.

## Read each warning as a diagnosis

A warning is a symptom with the doctor's best guess at a cause. Your job is to decide which of the nine
faults would produce it, and whether another one could too.

### D17: the rest pose differs from the reference arm's

<!-- benchtop:output reference/doctor-seed0-case-4.txt -->
```text
  ▲ warning  D17 · The rest pose differs from the reference arm's
    Episodes 0–49
    Compared with the reference fingerprint (the deployment arm), the arm rests before it moves at a
    shifted pose: elbow_flex.pos by −15° (medians over episodes; the tolerance is 2°). The arm was
    recalibrated since the reference was recorded, it is a different arm, or episodes start from
    another pose.
```

Every episode starts from the same rest pose, so the doctor can compare the recording arm's rest pose with
the deployment arm's. One joint, `elbow_flex`, reads 15° lower; the other five agree. "Episodes start from
another pose" would move several joints, or move them by different amounts in different episodes; a single
joint off by one constant in all 50 episodes is what a **calibration offset** looks like. A policy trained on
these numbers will command an elbow angle 15° away from where it should be, on an arm that reads it
correctly.

### D6: the state moves before the action

<!-- benchtop:output reference/doctor-seed0-case-5.txt -->
```text
  ▲ warning  D6 · The state moves before the action
    Episodes 0–49
    In episodes 0, 1, 2, 3, 4, 5, 6, 7, … (50 in total) the measured joints move 5.3 frames before
    the commands that should cause them (median). The arm cannot anticipate its commands, so the
    action column is recorded late against the state.
```

An action is the target the arm is told to reach; the state follows it a frame or two later. Here the
state moves first, by about 5 frames in every episode, which is impossible for a real arm. Something shifted
the action column against the state: **actions and states are misaligned** (`action-lag`). The doctor
measures 5.3 frames from the motion itself; the exact shift is a whole number of frames near that.

### D16: the statistics do not match the data

<!-- benchtop:output reference/doctor-seed0-case-6.txt -->
```text
  ▲ warning  D16 · The statistics do not match the data
    meta/stats.json disagrees with statistics recomputed from the data for action,
    observation.state: observation.state shoulder_pan.pos min: −0.922 stored, −52.835 in the data;
    observation.state shoulder_lift.pos min: −1.098 stored, −62.886 in the data; observation.state
    elbow_flex.pos min: −0.579 stored, −33.173 in the data (and 44 more). They are stale (episodes
    were deleted, added or edited after they were computed), so a policy normalises with the wrong
    ranges. ...
```

A policy does not see raw degrees: it **normalises** each input with the mean and spread in
`meta/stats.json`. Here the stored minimum of `shoulder_pan.pos` is −0.922 while the data go down to −52.8.
Look at the ratio: 52.835 / 0.922 ≈ 57.3, the number of degrees in a radian. The statistics were computed
when the data were still in radians, before the conversion to degrees: the **normalisation statistics are
stale** (`stale-stats`), and every normalised joint angle is about 57 times too large. Check the other two
joints quoted: 62.886 / 1.098 and 33.173 / 0.579 give the same 57.3, a unit conversion rather than a few
episodes added after the statistics were computed, which would change each joint's range differently.

## What the doctor sees, and what it cannot

Of the nine faults, the doctor has a check aimed at five: `calibration-offset` (D17, and D5 when the offset
pushes a joint out of its range), `action-lag` (D6), `stale-stats` (D16), `idle-start` (D4, idle frames at
the start of episodes) and `flipped-gripper` (D5, a gripper whose readings run the wrong way). The other four
need you:

- `wrong-fps`, `mixed-strategies` and `leader-in-view` live in the files, but break no rule the doctor checks:
  every frame is valid on its own. Chapter&nbsp;3 measures them.
- `camera-moved` lives only in the deployment (the optional vision case). The dataset is perfect; the camera
  the policy will see at evaluation is not where it was while recording.

## You keep

- The doctor's report on each of your cases, and a first diagnosis for each warning, written in your sheet's
  `evidence` field with the numbers that support it.
- The leads the doctor printed without warning about: frame counts and info findings that differ between
  cases.
