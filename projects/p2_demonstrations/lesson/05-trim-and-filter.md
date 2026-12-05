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
  1,332 frames instead of 2,364: 44&nbsp;% of your demonstrations gone to fix 7.8&nbsp;% of the frames. A
  clean score on less data is not a better dataset. Filtering is the right tool when whole episodes are bad
  (a failure, a second strategy, an episode abandoned halfway), and the wrong one for a pause.
- **The doctor lost the region.** The first line about D11 is gone ("D11 judges coverage of the pick_place
  task's in_distribution region"), and two *info* findings took its place. `lerobot-edit-dataset` writes a
  standard LeRobot dataset and does not copy Benchtop's recording log (`meta/benchtop/recording.json`),
  which is where the doctor read the task's region from. Without it D11 can only describe the starts, not
  judge them. Keep the original folder: it is what you hand in, and the edited copy is for training.

## Trimming: cut the still frames

The better fix for a pause keeps the episode and removes only the still frames at its start, leaving
about one second (a policy should see a moment of the start pose). The doctor's D4 finding says how
long each pause is; the frames to keep are those from that point on.

LeRobot 0.7 has no command that cuts frames out of an episode: `lerobot-edit-dataset` deletes, splits and
merges whole episodes. Trimming means writing a new dataset with fewer frames per episode, and recomputing
its statistics. P2's starter code has a small function for you to complete that does it; until you have it,
the fix is at the source:

- **Press Enter only when you are ready to move.** `benchtop teleop` does not record while it waits for
  Enter; look at the scene first, then start.
- **Discard rather than pause.** If you lose track mid-episode, press Backspace and take the next seed,
  instead of holding still while you think.

Re-recording five or ten episodes costs a few minutes. Every hour spent on the data is repaid in every
policy trained on it.

!!! note "When the score is above the bar"

    Your dataset scores 96, above Distinction's 90, with the warning still in it. That is deliberate: the bar
    leaves room for a demonstrator who hesitates now and then, as real ones do. A hesitation in every
    episode would cost all of D4's share (10 of the 155 points of weight that ran: a score of 93); gripper
    chatter in every episode on top would cost D8's too, and the score would fall to 87. The score tells you where to look, and the findings tell you what it would teach.

**You keep:** the original `outputs/pick_place-teleop/` for the hand-in (the filtered copy is not graded).
Next: [What the doctor checks](06-what-the-doctor-checks.md).
