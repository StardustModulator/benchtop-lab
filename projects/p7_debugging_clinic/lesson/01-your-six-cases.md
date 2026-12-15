---
title: "P7 · 1. Your six cases"
description: Generate your six debugging-clinic cases from your seed, look inside a case folder (the brief, case.json and the dataset) and write the empty diagnosis sheet you will fill in as you go.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P7 · Chapter 1
{ .eyebrow }

# Your six cases

A **case** is what a colleague would hand you when their project does not work: a dataset of demonstrations,
and a description of how the trained policy is deployed. One thing in it is wrong. This chapter generates your
six cases and shows you what is in each.
{ .lead }

## The nine possible faults

Each case carries exactly one **fault**, a mistake planted on purpose. There are nine kinds, the mistakes that
most often sink real SO-101 projects (PLAN §5.3). `benchtop clinic list` prints them; they are the multiple-choice
options of your diagnoses.

```bash
uv run benchtop clinic list
```

<!-- benchtop:output reference/clinic-list.txt -->
```text
#  Diagnosis           What it means
1  calibration-offset  One joint's calibration differs between the recording arm and the deployment
                       arm.
2  camera-moved        The camera moved between training and evaluation.
3  leader-in-view      A cue present only while recording gives the answer away (like the leader arm
                       in view).
4  mixed-strategies    Two different ways of doing the task are mixed in the demonstrations.
5  wrong-fps           The frame rate in the metadata is wrong.
6  stale-stats         The normalisation statistics are stale.
7  action-lag          Actions and states are misaligned by a few frames.
8  idle-start          The episodes start with idle frames.
9  flipped-gripper     The gripper's units are flipped.
Every case carries one of these. Cases come from your seed: benchtop clinic generate --seed N --out cases
```

Your six cases carry six *different* faults, so exactly three of the nine never appear in your set. Without
`--vision`, all six come from the eight state-based faults: the policy sees joint positions and the poses of
the cube and the box, never a picture, so everything trains quickly on a CPU.

## Generate your cases

`benchtop clinic generate` records successful `pick_place` demonstrations with the scripted expert from P1,
plants each case's fault and writes six LeRobot datasets. Use your own seed in place of `0`.

!!! question "Predict"

    Each case holds 50 demonstrations of about 9&nbsp;seconds each. How long will generating all six take on
    your machine: seconds, minutes or hours? What will the command print about the faults?

**Run.**

```bash
time uv run benchtop clinic generate --seed 0 --out outputs/cases
```

<!-- benchtop:output reference/generate-seed0.txt -->
```text
   Case    Episodes  Cameras  Folder
✓  case-1        50  none     outputs/cases/case-1
✓  case-2        50  none     outputs/cases/case-2
✓  case-3        50  none     outputs/cases/case-3
✓  case-4        50  none     outputs/cases/case-4
✓  case-5        50  none     outputs/cases/case-5
✓  case-6        50  none     outputs/cases/case-6
Next: read outputs/cases/case-1/BRIEF.md

real	1m36.532s
```

**Explain.** About a minute and a half on the build machine, shared with other work: the simulator runs much
faster than real time, and nothing is filmed. Nothing printed says which case carries which fault, and
nothing ever will: the labels `case-1` … `case-6` are shuffled by your seed. The same seed gives the same
cases, byte for byte, so `--out` can be deleted and regenerated whenever you like.

## Inside a case folder

```text
outputs/cases/case-1/
├── BRIEF.md            start here: what you have and what to hand in
├── case.json           the case's metadata: seed, episodes, how the policy is deployed
└── dataset/            a LeRobotDataset v3 (meta/info.json, meta/stats.json, data/, meta/episodes/)
    └── meta/benchtop/calibration-reference.json   the deployment arm's calibration fingerprint
```

`BRIEF.md` is written like a message from the colleague. Every case's brief has the same shape, so the brief
alone cannot give a fault away:

```markdown
A colleague recorded 50 demonstrations of `pick_place` (“Put the red cube in the box.”) and wants a policy
that works when it is deployed. Something in the recording or in the deployment is wrong. Find what,
without being told, and fix it.
```

Its table lists what the policy sees. In every state case, `observation.environment_state` holds 17
numbers: the cube's pose (`cube.*`, 7), the box's pose (`box.*`, 7) and three `tracker.*` readings, a
position sensor that follows the leader arm (the arm a person moves to teleoperate, P2). `case.json` says
how the policy is deployed: `pick_place` at 30 frames a second, with the same 17 inputs.

The brief's second request, the success rate after your fix, is measured by deploying the policy you train
on your fixed copy with `benchtop clinic deploy` (chapter&nbsp;4); your sheet describes the fix as well.

Two words you will use all through this project:

- The **recording** is everything that produced the dataset: the arm, its calibration, the recorder, the
  scripts that wrote the files. A fault in the recording is *in the files*: you can find it by reading them.
- The **deployment** is where the trained policy runs: the arm, the cameras and sensors, at evaluation. A
  fault in the deployment is *not in the files*; you find it by comparing what the dataset says with what
  the deployment will give the policy.

## Write your diagnosis sheet

Your answers go in one file, `outputs/diagnoses.yaml`. Write the empty sheet now, with your seed:

```bash
uv run benchtop clinic sheet --seed 0 --out outputs/diagnoses.yaml
```

It lists the nine options in a comment and has one entry per case. For each case you fill in three things:

```yaml
  case-1:
    diagnosis: leader-in-view   # a fault id, or its number (3)
    evidence: >-
      What you looked at and what it showed: at least 30 words.
    fix: >-
      What you changed, and how you checked that it worked: at least 20 words.
```

Leave a diagnosis empty until you have evidence for it. The [sheet's format](../../reference/clinic.md#the-diagnosis-sheet)
is published as a JSON Schema, so an editor with YAML support checks it as you type.

## You keep

- Six case folders in `outputs/cases/`, generated from your seed.
- `outputs/diagnoses.yaml`, empty for now.
