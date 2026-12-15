---
title: "P7 · 4. Fix and verify"
description: Fix each clinic fault at its source without touching the deployment, check first that the symptom that found it is gone, then deploy the fixed policy to measure restored success against the clean baseline (provisional bar).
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
| `calibration-offset` | undo the offset on that joint in `observation.state` and `action` (seed 0: D17 reports `elbow_flex.pos` shifted by −15°, so add 15°), or restore the old calibration and re-record | D17: rest pose within 2° of the reference |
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

## Write the fixes with the starter

The starter, `starter/fix_case.py`, does the bookkeeping of a fix for you: it reads a case, applies one fix to every episode, gives
each episode its success label back on its last frame, recomputes the statistics and writes a fixed copy
with the case's `case.json` and `BRIEF.md`. What it leaves to you are six small numpy functions, one per
fault that needs a change to the frames; each takes one episode's columns (feature name → an array with
one row per frame) and returns the fixed columns.

| TODO | Function | Fault |
| --- | --- | --- |
| 1 | `undo_calibration_offset(columns, joint, offset)` | `calibration-offset` |
| 2 | `realign_actions(columns, lag)` | `action-lag` |
| 3 | `trim_idle_start(columns)` | `idle-start` |
| 4 | `resample_to_30fps(columns)` | `wrong-fps` |
| 5 | `unflip_gripper(columns)` | `flipped-gripper` |
| 6 | `park_tracker(columns, tracker, parked)` | `leader-in-view` |

`stale-stats` needs no function (writing the copy recomputes the statistics) and neither does
`mixed-strategies` (pass the episodes to drop with `--drop`). `camera-moved` is fixed in training, so the
script refuses it. Each TODO stops with a hint until it is done; check your functions on small made-up
episodes before you run them on a case:

```bash
P7_CHECK=starter uv run pytest tests/test_p7_fix.py -q
uv run python starter/fix_case.py outputs/cases/case-4 --fix calibration-offset \
  --joint elbow_flex --offset -15 --out outputs/fixes/case-4
```

`--offset` is the shift D17 printed, sign included; the function subtracts it. Then check that the symptom
in the table's last column is gone, exactly as the worked fix below does for stale statistics. The
reference solution, in `solution/fix_case.py`, fixed all six seed-0 cases this way: D17, D6 and D16 pass on
the fixed copies, case-1's tracker no longer moves, case-2 has 259 frames and a peak speed like the other
cases', and case-3 keeps its five episodes of one strategy (recorded on 10-episode cases in the project's
end-to-end test).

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
   fault. Your instructor trains a policy on it with the project's recipe, deploys it the way the case says
   and gives you its record, `outputs/clean/case-N-clean/deployment.json`.
2. **Your fixed policy.** You train the same recipe on your fixed copy (with your training settings) and
   deploy it the same way, on the same evaluation seeds:

    ```bash
    uv run benchtop clinic deploy outputs/fixes/case-4 \
      --policy outputs/train/case-4/checkpoints/last/pretrained_model
    ```

    `benchtop clinic deploy` applies the case's hidden conditions (the knocked camera, the parked leader's
    tracker), runs the `val` split's first 50 seeds and writes `outputs/fixes/case-4/deployment.json`: which
    seeds succeeded, and which policy ran (a SHA-256 of its files). `--policy expert` runs the scripted
    expert instead, which shows a case can be solved; the grade never counts it.
3. **The bar.** Your fix restores the case if your policy's success is within 10 percentage points of the
   clean baseline's: a baseline of 60&nbsp;% needs 50&nbsp;% or more. The 10 points are PLAN's bar and
   compare point estimates. They are not a statistical test: on 50 episodes each, two policies that are
   equally good differ by about 10 points from chance alone (a 60&nbsp;% rate has a standard error of about
   7 points, so a difference of two has about 10), which is why the bar is provisional until it is measured
   with trained policies. A baseline that succeeds in 10&nbsp;% or less of its episodes cannot show anything
   (even a policy that never succeeds is "within 10 points" of it), so the grade does not compare with it.

The report card then gives, for each case you deployed, both success rates or why they were not compared
(another seed's case, different evaluation seeds, fewer than 50 episodes, the baseline's own checkpoint,
the scripted expert); it never names a fault.

!!! warning "Provisional"

    No policy has yet been trained on the clinic's cases with the project's recipe: how much each fault
    costs, how often the clean baseline succeeds and whether 50 episodes tell a fix from chance are not
    measured (ADR-068). Until they are, the 10-point bar is PLAN's value, not a calibrated one.

## You keep

- A fixed copy of each case in `outputs/fixes/`, and in your sheet a `fix` for each: what you changed and the
  observation that shows the symptom is gone.
- Once you have trained on them, a deployment record of each fixed policy (`outputs/fixes/case-N/deployment.json`).
