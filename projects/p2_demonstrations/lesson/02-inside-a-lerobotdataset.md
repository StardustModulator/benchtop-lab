---
title: "P2 · 2. Inside a LeRobotDataset"
description: Follow a frame from the episode table to the data files, and see how a policy that predicts chunks of 30 actions samples a LeRobotDataset v3, padding included.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 2 of 7
{ .eyebrow }

# Inside a LeRobotDataset

In P0 you opened a dataset through LeRobot. This chapter opens the files underneath, then asks the question
that matters for training: when a policy draws a frame, what exactly does it get?
{ .lead }

## Episodes, frames and files

A **LeRobotDataset v3** keeps two tables. The **episode table** (`meta/episodes/`) has one row per episode:
its length and where its frames are. The **frame table** (`data/`) has one row per frame, every episode back
to back. Both are split into Parquet files (a compressed, column-by-column table format), so that a dataset of a million frames never has to be read whole.
The [LeRobotDataset v3 primer](../../concepts/lerobot-dataset.md) has the full layout.

!!! question "Predict"

    Your dataset holds 100 episodes and 25,993 frames. How many files will its frame table be split into, and
    which frame of the whole dataset is the first frame of episode 1?

**Run.** Save this as `outputs/internals.py`:

```python
import json

import pandas as pd

root = "outputs/pick_place-expert"
info = json.load(open(f"{root}/meta/info.json"))
for key in ("codebase_version", "total_episodes", "total_frames", "chunks_size", "data_path"):
    print(f"{key:<17}", info[key])
episodes = pd.read_parquet(f"{root}/meta/episodes")
print("episode columns:", [c for c in episodes.columns if not c.startswith("stats/")][:8], "...")
print(
    episodes[["episode_index", "length", "dataset_from_index", "dataset_to_index"]]
    .head(3)
    .to_string(index=False)
)
frames = pd.read_parquet(f"{root}/data")
print("frame columns:", list(frames.columns))
print(frames[["episode_index", "frame_index", "index", "timestamp"]].iloc[258:262].to_string(index=False))
```

```bash
uv run python outputs/internals.py
ls outputs/pick_place-expert/data/chunk-000
```

```text
codebase_version  v3.0
total_episodes    100
total_frames      25993
chunks_size       1000
data_path         data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet
episode columns: ['episode_index', 'tasks', 'length', 'data/chunk_index', 'data/file_index', 'dataset_from_index', 'dataset_to_index', 'meta/episodes/chunk_index'] ...
 episode_index  length  dataset_from_index  dataset_to_index
             0     260                   0               260
             1     260                 260               520
             2     260                 520               780
frame columns: ['observation.state', 'observation.environment_state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
 episode_index  frame_index  index  timestamp
             0          258    258   8.600000
             0          259    259   8.633333
             1            0    260   0.000000
             1            1    261   0.033333
file-000.parquet  file-003.parquet  file-006.parquet  file-009.parquet
file-001.parquet  file-004.parquet  file-007.parquet
file-002.parquet  file-005.parquet  file-008.parquet
```

**Explain.**

- **Two counters per frame.** `frame_index` counts within an episode and restarts at 0; `index` counts
  across the whole dataset. Episode 1 starts at `index` 260 because episode 0 holds frames 0–259; the
  episode table says so directly (`dataset_from_index` 260, `dataset_to_index` 520, the end not
  included). `timestamp` is `frame_index / 30`: time since the episode began.
- **Ten files, not one.** `benchtop demo` writes the dataset to disk every 10 episodes (its
  `--checkpoint-every`), and each checkpoint closes a file, so the frames sit in ten files of ten episodes.
  LeRobot would also start a new file when one grows past its size limit. Training reads them all the same
  way; the episode table's `data/file_index` says which file holds which episode.
- **`observation.environment_state`** is the 14 numbers of the cube's and the box's poses (position in
  metres, orientation as a quaternion, four numbers that encode a 3D rotation). A policy does not get them in P4's vision setting, but the doctor uses
  them in chapter 4 to see where the cube started.

## What a policy samples

Training does not walk through episodes in order. It draws frames at random, and for each one it asks for
some *future* frames too. **ACT** (Action Chunking with Transformers, the policy you meet in P3) predicts
several actions at once, a **chunk**: 100 by default in LeRobot (3.3&nbsp;s at 30&nbsp;fps), fewer when you
set its `chunk_size`. This chapter asks for chunks of 30 (one second) to keep the output short. LeRobot
builds the chunk for you from `delta_timestamps`, a list of time offsets per feature.

!!! question "Predict"

    Episode 0 has 260 frames. If you ask for the 30 actions that follow frame 245, or frame 259 (its last),
    what can LeRobot give you, since the episode ends first?

**Run.** Save this as `outputs/chunks.py`:

```python
from lerobot.datasets import LeRobotDataset

chunk = [k / 30 for k in range(30)]  # this frame's action and the next 29: one second at 30 fps
dataset = LeRobotDataset(
    "local/pick_place-demo", root="outputs/pick_place-expert", delta_timestamps={"action": chunk}
)
for index in (0, 245, 259):
    item = dataset[index]
    pad = item["action_is_pad"]
    print(
        f"frame {index:>3} (episode {int(item['episode_index'])}, step {int(item['frame_index'])}):",
        f"action chunk {tuple(item['action'].shape)}, {int(pad.sum())} padded",
    )
```

```bash
uv run python outputs/chunks.py
```

```text
frame   0 (episode 0, step 0): action chunk (30, 6), 0 padded
frame 245 (episode 0, step 245): action chunk (30, 6), 15 padded
frame 259 (episode 0, step 259): action chunk (30, 6), 29 padded
```

**Explain.** A chunk never crosses into the next episode. Near the end, LeRobot fills the missing steps by
repeating the episode's last action and marks them in `action_is_pad`, so the policy's loss can ignore
them. Frame 245 has 15 real actions (its own and the 14 after it) and 15 padded ones; frame 259 has one
real action, its own.

Two lessons for the data you record follow from this:

- **What happens near the end of an episode is learned from short chunks.** If an episode ends long after
  the task was done, its last second is the arm holding still, and the policy learns "hold still" from
  every frame there. Benchtop's recorders stop at the first successful step for that reason.
- **Every frame is a training example, the still ones included.** Sampling does not skip frames where
  nothing happens. If the arm waits for two seconds before moving, sixty frames teach the policy that, in
  this scene, the right action is to wait. That is the doctor's check D4, and chapter 5 is about removing
  such frames.

**You keep:** how a frame, an episode and a chunk relate. Next: [Demonstrations by hand](03-demonstrations-by-hand.md).
