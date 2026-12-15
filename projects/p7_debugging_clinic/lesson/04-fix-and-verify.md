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
2. **the training settings** (the recipe, how long and how hard it trains, augmentation; never which inputs it
   reads, since the deployment sends them all);
3. **the policy** you train on it.

It may never change how the case is deployed (`case.json`'s `deployment`), and it should change only what
the fault broke: a fix that also throws away half the good data costs success of its own.

## A fix for each fault

| Fault | Fix at the source | The symptom that must go |
| --- | --- | --- |
| `calibration-offset` | undo the offset on that joint in `observation.state` and `action` (seed 0: D17 reports `elbow_flex.pos` shifted by −15°, so add 15°), or restore the old calibration and re-record | D17: rest pose within 2° of the reference |
| `camera-moved` | train so the policy does not depend on the exact camera pose: camera-pose and crop augmentation (P4), more weight on the wrist view if there is one | success under a moved camera; graded with a camera-pose perturbation |
| `leader-in-view` | make the tracker read the parked leader in every frame, as it will at deployment (`fix_case.py --fix leader-in-view`); the policy keeps all its inputs | tracker travel 0, like the other cases |
| `mixed-strategies` | keep one strategy: drop the other's episodes, the list `probes.py --episodes` prints, with `fix_case.py --drop` (or `lerobot-edit-dataset --operation.type delete_episodes --operation.episode_indices "[1, 3, …]"`); or train a policy that keeps both modes (Diffusion Policy, P5) | wide grasps at the level of the other cases |
| `wrong-fps` | resample to 30 frames a second, interpolating the dropped frames | frames and peak speed like the other cases' |
| `stale-stats` | recompute `meta/stats.json` from the data | D16 passes |
| `action-lag` | shift the action column earlier by the lag, dropping the frames at the end that have no action | D6 passes |
| `idle-start` | trim the still frames at the start of each episode | D4 passes |
| `flipped-gripper` | replace the gripper by 100 minus its value, in state and action | D5 passes; the gripper falls as the jaws close |

Two of these are worth a second look:

- **Why not set the metadata to 15 fps for `wrong-fps`?** Because the deployment runs at 30. A policy trained
  at 15 would be asked for an action twice as often as it learned; the honest fix makes the data match the
  deployment, not the other way round.
- **Why park the tracker instead of deleting its columns?** The deployment still sends all 17 numbers (the
  case's `environment_state`), and a policy must read what its deployment gives: `benchtop clinic deploy`
  refuses one trained on 14. Parking the readings keeps the columns and takes the shortcut away.

Make every fix in a copy (`outputs/fixes/case-N/`), never in `outputs/cases/`: the grader checks your sheet
against the generated cases, and you will want the broken case to compare with.

## Write the fixes with the starter

The starter, `starter/fix_case.py`, does the bookkeeping of a fix for you: it reads a case, applies one fix to
every episode, gives each episode its success label back on its last frame, recomputes the statistics and
writes a fixed copy with the case's `case.json` and `BRIEF.md`. What it leaves to you are six small numpy
functions, one per fault that needs a change to the frames; each takes one episode's columns (feature name
→ an array with one row per frame) and returns the fixed columns.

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
```

Then run each fix with what your evidence says. The three settings come from the doctor and the probes:

- `--joint` and `--offset` (calibration-offset): the joint and the shift D17 printed, sign included; the
  function subtracts it. D17 prints a proper minus sign (−), which the script accepts as typed or copied.
- `--lag` (action-lag): D6's lead in frames, rounded. In seed 0, D6 measures 5.3, so `--lag 5`.
- `--drop` (mixed-strategies): the episodes `lesson/code/probes.py --episodes` lists for the strategy you
  drop. Dropping more than that throws away good data.

For the worked example (seed 0; your cases, numbers and lists differ), from the project folder:

```bash
uv run python starter/fix_case.py outputs/cases/case-1 --fix leader-in-view --out outputs/fixes/case-1
uv run python starter/fix_case.py outputs/cases/case-2 --fix wrong-fps --out outputs/fixes/case-2
uv run python starter/fix_case.py outputs/cases/case-3 --fix mixed-strategies \
  --drop "1, 3, 7, 9, 11, 13, 15, 17, 19, 21, 25, 27, 29, 31, 35, 37, 39, 41, 47, 49" --out outputs/fixes/case-3
uv run python starter/fix_case.py outputs/cases/case-4 --fix calibration-offset \
  --joint elbow_flex --offset −15 --out outputs/fixes/case-4
uv run python starter/fix_case.py outputs/cases/case-5 --fix action-lag --lag 5 --out outputs/fixes/case-5
# case-6 (stale-stats): the worked fix below goes through it step by step
```

**Check the symptom is gone.** The reference solution (`solution/fix_case.py`) fixed all six seed-0 cases
this way; the probes on the fixed copies (`uv run python lesson/code/probes.py outputs/fixes`) now show no
case standing out:

<!-- benchtop:output reference/probes-seed0-fixed.txt -->
```text
case     episodes  frames  seconds  peak speed  wide grasps  tracker travel
                   median   median         °/s            %              mm
case-1         50     260      8.7          88            2               0
case-2         50     259      8.6          86            2               0
case-3         30     260      8.7          87            0               0
case-4         50     260      8.7          88            2               0
case-5         50     255      8.5          85            2               0
case-6         50     260      8.7          91            6               0
```

Compare chapter 3's table: case-1's tracker no longer travels (218&nbsp;mm before), case-2 has 259 frames
and peaks at 86&nbsp;°/s like the others (130 frames and 172&nbsp;°/s before), and case-3 keeps 30 episodes
of one strategy with no wide grasps (40&nbsp;% before). The doctor (run in each fixed copy, as in
chapter&nbsp;2) passes D17, D6 and D16 on the fixed case-4, case-5 and case-6, 100/100 each; the worked fix
below goes through case-6 step by step:

<!-- benchtop:output reference/doctor-seed0-fixed.txt -->
```text
== case-4
 D6      Action–state lag          ✓ passed        15           0.0
 D16     Statistics sanity         ✓ passed        10           0.0
 D17     Calibration fingerprint   ✓ passed        10           0.0
✓ Score 100/100: 0 errors, 0 warnings, 2 info. Passes --fail-on error.
== case-5
 D6      Action–state lag          ✓ passed        15           0.0
 D16     Statistics sanity         ✓ passed        10           0.0
 D17     Calibration fingerprint   ✓ passed        10           0.0
✓ Score 100/100: 0 errors, 0 warnings, 2 info. Passes --fail-on error.
== case-6
 D6      Action–state lag          ✓ passed        15           0.0
 D16     Statistics sanity         ✓ passed        10           0.0
 D17     Calibration fingerprint   ✓ passed        10           0.0
✓ Score 100/100: 0 errors, 0 warnings, 2 info. Passes --fail-on error.
```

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
2. **Your fixed policy.** You train the same recipe on your fixed copy (with your training settings). The
   recipe is P3's MLP (P3 chapter&nbsp;2 explains every flag), pointed at the fixed dataset. (A vision case,
   made with `--vision`, gives camera pictures and joints instead of 17 numbers: train it with an image
   policy and camera-pose augmentation on a GPU as in P4, because `benchtop_mlp` refuses image inputs.)

    ```bash
    OMP_NUM_THREADS=2 uv run lerobot-train \
      --policy.type=benchtop_mlp --policy.discover_packages_path=benchtop_core.policies.mlp \
      --policy.hidden_dims='[256,256,256]' --policy.chunk_size=30 --policy.n_action_steps=30 \
      --policy.optimizer_lr=0.001 --policy.device=cpu --policy.push_to_hub=false \
      --dataset.repo_id=local/dataset --dataset.root=outputs/fixes/case-4/dataset \
      --steps=20000 --batch_size=256 --num_workers=2 --save_freq=20000 --log_freq=1000 \
      --trackio.enable=false --output_dir=outputs/train/case-4 --job_name=case-4
    ```

    In P3 this took 34&nbsp;minutes on the 8-core reference machine under load; it has not yet been run on a
    clinic case, so that time is *provisional* here. The policy reads every input the case gives (the
    joint state and all 17 environment-state numbers): the deployment always sends them, and
    `benchtop clinic deploy` refuses a policy that reads fewer. Then deploy it the same way as the
    baseline, on the same evaluation seeds:

    ```bash
    uv run benchtop clinic deploy outputs/fixes/case-4 \
      --policy outputs/train/case-4/checkpoints/last/pretrained_model
    ```

    `benchtop clinic deploy` applies the case's hidden conditions (the knocked camera, the parked leader's
    tracker), runs the first 50 seeds of the `val` split (starting positions kept for evaluation, never used
    to record any case) and writes `outputs/fixes/case-4/deployment.json`: which
    seeds succeeded, and which policy ran (a SHA-256 of its files). `--policy expert` runs the scripted
    expert instead, which shows a case can be solved; the grade never counts it.
3. **The bar.** Your fix restores the case if your policy's success is within 10 percentage points of the
   clean baseline's: a baseline of 60&nbsp;% needs 50&nbsp;% or more. The 10 points are PLAN's bar and
   compare point estimates; they are not a statistical test. On 50 episodes, a 60&nbsp;% rate has a standard
   error of about 7 points, so the difference between two equally good policies has one of about 10. A fix
   that restores success completely therefore still misses the bar about one time in six, by chance, which
   is why the bar stays provisional until it is measured with trained policies. A baseline that succeeds in
   10&nbsp;% or less of its episodes cannot show anything (even a policy that never succeeds is "within
   10 points" of it), so the grade does not compare with it.

**Studying alone?** Make the baselines yourself, but only after you have graded your diagnoses: a clean
variant set beside its case gives the answer away. `uv run benchtop clinic generate --seed N --clean --out
outputs/clean` writes `outputs/clean/case-N-clean` (hidden from `--help` for that reason); train on each
exactly as above and deploy it with `benchtop clinic deploy outputs/clean/case-N-clean --policy …`.

The report card then gives, for each case you deployed, both success rates or why they were not compared
(another seed's case, different evaluation seeds, fewer than 50 episodes, the baseline's own checkpoint,
the scripted expert); it never names a fault.

!!! warning "Provisional"

    No policy has yet been trained on the clinic's cases with the project's recipe: how much each fault
    costs, how often the clean baseline succeeds and whether 50 episodes tell a fix from chance are not
    measured (ADR-071). Until they are, the 10-point bar is PLAN's value, not a calibrated one.

## You keep

- A fixed copy of each case in `outputs/fixes/`, and in your sheet a `fix` for each: what you changed and the
  observation that shows the symptom is gone.
- Once you have trained on them, a deployment record of each fixed policy
  (`outputs/fixes/case-N/deployment.json`).
