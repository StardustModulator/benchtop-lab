---
title: "P7 · 4. Fix and verify"
description: Fix each clinic fault at its source without touching the deployment, check first that the symptom that found it is gone, then how restored success is measured against the clean baseline (provisional).
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P7 · Chapter 4
{ .eyebrow }

# Fix and verify

A diagnosis is a claim; a fix that works is the proof. This chapter fixes each fault where it was made, checks
that the evidence which found it is gone, and explains how the clinic decides whether success came back.
{ .lead }

## The rule: fix the recording, never the deployment

The deployment is the real world your policy must work in: you cannot ask the robot's owner to move the
camera back or to hold the leader arm forever. So a fix may change three things:

1. **the dataset** (rewrite, trim, resample or drop episodes, recompute its statistics);
2. **the training settings** (the recipe, augmentation, which inputs the policy reads, chosen by name);
3. **the policy** you train on it.

It may never change how the case is deployed (`case.json`'s `deployment`), and it should change only what
the fault broke: a fix that also throws away half the good data costs success of its own.

## A fix for each fault

| Fault | Fix at the source | The symptom that must go |
| --- | --- | --- |
| `calibration-offset` | undo the offset on that joint in `observation.state` and `action` (seed 0: +15° on `elbow_flex.pos`), or restore the old calibration and re-record | D17: rest pose within 2° of the reference |
| `camera-moved` | train so the policy does not depend on the exact camera pose: camera-pose and crop augmentation (P4), more weight on the wrist view if there is one | success under a moved camera; graded with a camera-pose perturbation |
| `leader-in-view` | leave the `tracker.*` inputs out of what the policy reads (or, in training, replace them with the parked reading they will have at deployment) | the policy's input list has no `tracker.*` |
| `mixed-strategies` | keep one strategy (drop the other's episodes with `lerobot-edit-dataset --operation.type delete_episodes --operation.episode_indices "[1, 3, …]"`, the list `probes.py --episodes` prints), or train a policy that keeps both modes (Diffusion Policy, P5) | wide grasps at the level of the other cases |
| `wrong-fps` | resample to 30 frames a second, interpolating the dropped frames | frames and peak speed like the other cases' |
| `stale-stats` | recompute `meta/stats.json` from the data | D16 passes |
| `action-lag` | shift the action column earlier by the lag, dropping the frames at the end that have no action | D6 passes |
| `idle-start` | trim the still frames at the start of each episode | D4 passes |
| `flipped-gripper` | replace the gripper by 100 minus its value, in state and action | D5 passes; the gripper falls as the jaws close |

Two of these are worth a second look:

- **Why not set the metadata to 15 fps for `wrong-fps`?** Because the deployment runs at 30. A policy trained
  at 15 would be asked for an action twice as often as it learned; the honest fix makes the data match the
  deployment, not the other way round.
- **Why leave `tracker.*` out instead of deleting it?** The deployment still sends all 17 numbers (the case's
  `environment_state`). Choosing a policy's inputs by name is a training setting; deleting columns from the
  deployment is not yours to do.

Make every fix in a copy (`outputs/fixes/case-N/`), never in `outputs/cases/`: the grader checks your sheet
against the generated cases, and you will want the broken case to compare with.

## A worked fix: stale statistics

!!! question "Predict"

    In the worked example, case-6's statistics describe radians while the data are in degrees. After you
    recompute them, which of the doctor's checks will change, and what will the score be? Could any other
    check get worse?

**Run.** Copy the case, recompute the statistics with LeRobot's own tool (the command the doctor suggested),
and run the doctor again:

```bash
mkdir -p outputs/fixes && cp -r outputs/cases/case-6 outputs/fixes/case-6
(cd outputs/fixes/case-6 && time uv run lerobot-edit-dataset --repo_id local/dataset --root dataset \
  --new_repo_id local/dataset --new_root dataset --operation.type recompute_stats --operation.overwrite true)
(cd outputs/fixes/case-6 && uv run benchtop data check dataset \
  --calibration-reference dataset/meta/benchtop/calibration-reference.json)
```

<!-- benchtop:output reference/fix-stats-case-6.txt -->
```text
WARNING ... Overwriting dataset stats in-place at ./outputs/fixes/case-6/dataset. The original stats will be lost.
INFO ... Recomputing stats for local/dataset
⋮
INFO ... Stats recomputed successfully
⋮
real	0m7.389s
```

<!-- benchtop:output reference/doctor-seed0-case-6-fixed.txt -->
```text
 D16     Statistics sanity         ✓ passed        10           0.0
 D17     Calibration fingerprint   ✓ passed        10           0.0
⋮
✓ Score 100/100: 0 errors, 0 warnings, 2 info. Passes --fail-on error.
```

**Explain.** Seven seconds, and D16 passes: the score goes from 98 to 100 and no other check changed, because
only `meta/stats.json` was rewritten; not one frame moved. That is what a fix at the source looks like: it
removes exactly the evidence that found the fault. A fix that silences a warning without removing its cause
(raising a threshold, deleting the check's input) would also pass the doctor, which is why the clinic's last
word is not the doctor but success.

## Does success come back?

A fault matters only if it costs success, and a fix counts only if it gives it back. The clinic measures
that the same way for every case:

1. **The clean baseline.** Every case has a *clean variant*, the same demonstrations recorded without the
   fault. Your instructor trains a policy on it with the project's recipe and deploys it the way the case
   says: its success rate is what the case gives without its fault.
2. **Your fixed policy.** You train the same recipe on your fixed dataset (with your training settings) and
   it is deployed the same way, on the same evaluation seeds.
3. **The bar.** Your fix restores the case if your policy's success is within 10 percentage points of the
   clean baseline's: a baseline of 60&nbsp;% needs 50&nbsp;% or more. The 10 points are PLAN's bar and
   compare point estimates. They are not a statistical test: on 50 episodes each, two policies that are
   equally good differ by about 10 points from chance alone (a 60&nbsp;% rate has a standard error of about
   7 points, so a difference of two has about 10), which is why the bar is provisional until it is measured
   with trained policies and an evaluation size is fixed.

!!! warning "Provisional"

    The deployment harness that grades a clinic policy in its case's deployment (the knocked camera, the
    parked leader's tracker) is not released yet, and no policy has yet been trained on the clinic's cases:
    the 10-point bar and the claim that each fault costs success are not measured. Until then, write in your
    sheet's `fix` field what you changed and which evidence shows the symptom is gone.

## You keep

- A fixed copy of each case in `outputs/fixes/`, and in your sheet a `fix` for each: what you changed and the
  observation that shows the symptom is gone.
