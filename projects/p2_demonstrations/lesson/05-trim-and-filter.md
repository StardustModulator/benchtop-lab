---
title: "P2 · 5. Trim and filter"
description: Decide between trimming frames, deleting episodes and re-recording, measure what deleting costs with LeRobot's own dataset editor, and keep failed and idle demonstrations out of training.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 5 of 7
{ .eyebrow }

# Trim and filter

A dataset with a problem in it has three possible fixes: cut the bad frames out of an episode (**trim**),
drop whole episodes (**filter**), or record again. Each one costs something. This chapter shows what, with
the warning your teleoperated dataset already has.
{ .lead }

## What to keep out, and why

Behaviour cloning copies every frame with the same weight. So, before training, keep out:

| What | What a policy learns from it | Doctor check |
| --- | --- | --- |
| **Failed episodes** | the moves that led to failure, as if they were right | D9 (needs success labels) |
| **Idle frames** at the start or end | that, in this scene, the right action is to wait | D4 |
| **Abandoned episodes**, much shorter than the rest | half a task, then nothing | D3 |
| **Chattering gripper** commands | to open and close for no reason | D8 |
| **A second strategy** you did not mean to show | the average of the two (chapter 4) | D10 |

Benchtop's recorders already keep the first one out: `benchtop demo` and `benchtop teleop` save only
successful episodes unless you pass `--keep-failures`, and every episode stops on the first step where the
task has succeeded, so there is no idle tail after success. Idle frames at the *start* are up to you.

## Filtering: delete the episodes

Your teleoperated dataset has one warning: four episodes start with 1.5&nbsp;s of stillness. The bluntest
fix is to drop them. LeRobot's own `lerobot-edit-dataset` can delete episodes, writing a new dataset and
leaving the original untouched.

!!! question "Predict"

    Delete episodes 0, 2, 4 and 8. What will the doctor's score be, and will the dataset still earn Merit?

**Run.**

```bash
uv run lerobot-edit-dataset --repo_id local/pick_place-teleop --root outputs/pick_place-teleop \
  --new_repo_id local/pick_place-teleop-filtered --new_root outputs/pick_place-teleop-filtered \
  --operation.type delete_episodes --operation.episode_indices "[0, 2, 4, 8]"
uv run benchtop data check outputs/pick_place-teleop-filtered
```

```text
INFO … Created new dataset with 6 episodes
INFO … Dataset saved to …/outputs/pick_place-teleop-filtered
INFO … Episodes: 6, Frames: 1332
⋮
Dataset doctor  outputs/pick_place-teleop-filtered
6 episodes · 1,332 frames · 30 fps · so_follower · LeRobotDataset v3.0
⋮
Findings
  • info  D11 · Where the cube starts
    The cube's 6 start positions (from observation.environment_state) span x 0.155–0.236 m, y −0.119
    to 0.129 m, and fall in 5 of the 9 cells of a 3×3 grid over that rectangle (starts per cell,
    rows by increasing x: 1 0 0 | 0 0 1 | 1 2 1). Without the area the starts should cover, the
    doctor cannot tell whether part of it is missing.
    ⋮

✓ Score 100/100: 0 errors, 0 warnings, 2 info. Passes --fail-on error.
```

**Explain.**

- **The score rose from 96 to 100, and the dataset no longer earns Merit.** It has 6 episodes, not 10, and
  1,332 frames instead of 2,364: 40&nbsp;% of the episodes and 44&nbsp;% of the frames gone, to fix the
  7.8&nbsp;% of the frames that were still. A
  clean score on less data is not a better dataset. Filtering is the right tool when whole episodes are bad
  (a failure, a second strategy, an episode abandoned halfway), and the wrong one for a pause.
- **The doctor lost the region.** On the original dataset, the doctor's output starts with "D11 judges
  coverage of the pick_place task's in_distribution region (from meta/benchtop/recording.json)" (chapter 3
  cut that line from its excerpt). On the copy that line is gone, and two *info* findings took its place.
  `lerobot-edit-dataset` writes a standard LeRobot dataset and does not copy Benchtop's recording log
  (`meta/benchtop/recording.json`), which is where the doctor read the task's region from. Without it D11
  can only describe the starts, not judge them. Keep the original folder: it is what you hand in, and the edited copy is for training.

## Trimming: cut the still frames

The better fix for a pause keeps the episode and removes only the still frames at its start, leaving
about one second (a policy should see a moment of the start pose). The doctor's D4 finding says how
long each pause is: drop the first (pause − 1&nbsp;s) of each episode it names, 0.5&nbsp;s here.

LeRobot 0.7 has no command that cuts frames out of an episode: `lerobot-edit-dataset` deletes, splits and
merges whole episodes (its `recompute_stats` operation redoes the statistics, but cuts nothing). Trimming
means writing a new dataset with fewer frames per episode, with the files of chapter 2: the frames, the
episode table's start and end indices, and the statistics. P2's starter code will have a small function for
you to complete that does it and keeps Benchtop's recording log. Until you have it, the fix is at the
source:

- **Press Enter only when you are ready to move.** `benchtop teleop` does not record while it waits for
  Enter; look at the scene first, then start.
- **Discard rather than pause.** If you lose track mid-episode, press Backspace and take the next seed,
  instead of holding still while you think.

To record again, move the old dataset aside (recording into an existing folder resumes it, and with ten
episodes saved there is nothing left to do), record a fresh one, and check it:

```bash
mv outputs/pick_place-teleop outputs/pick_place-teleop-first
uv run benchtop teleop pick_place --episodes 10 --cameras none --out outputs/pick_place-teleop
uv run benchtop data check outputs/pick_place-teleop
```

A second session is quicker than the first, because the keys are familiar by then. Every hour spent on the
data is repaid in every policy trained on it.

!!! note "What Distinction asks"

    Your dataset scores 96, above Distinction's score bar of 90, with the warning still in it: the score
    leaves room for a demonstrator who hesitates now and then, and chapter 6 shows how little a pause in
    every episode costs. So Distinction also asks that no episode of the teleoperated dataset you hand in
    starts with more than 1&nbsp;s of stillness: the doctor's D4 must name none. Record again without the
    pauses, or trim them with the starter code's function; either way, hand in a dataset that still has
    Benchtop's recording log, which a copy made by `lerobot-edit-dataset` does not.

**You keep:** `outputs/pick_place-teleop/`, without idle starts if you aim for Distinction (the filtered
copy is not graded).
Next: [What the doctor checks](06-what-the-doctor-checks.md).
