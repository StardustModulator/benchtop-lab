---
title: "P0 · 5. Look inside the dataset"
description: Open your five-episode recording as a LeRobotDataset v3, read its features, episodes, statistics and videos, and check it with the dataset doctor.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 5 of 7
{ .eyebrow }

# Look inside the dataset

Every policy you train later will see the world only through a dataset like this one. Before trusting one,
look at it: what was recorded, in which units, how long each episode is, and whether anything is off.
{ .lead }

## The folder

A **LeRobotDataset v3** is a folder of ordinary files:

```text
outputs/reach-teleop/
  meta/info.json                                  # features, fps, robot type, counts
  meta/stats.json                                 # min, max, mean, std of every feature
  meta/tasks.parquet                              # the task instructions, one per row
  meta/episodes/chunk-000/file-000.parquet        # one row per episode: length, where its frames are
  data/chunk-000/file-000.parquet                 # one row per frame: state, action, time, indices
  videos/observation.images.front/chunk-000/file-000.mp4
  videos/observation.images.wrist/chunk-000/file-000.mp4
  meta/benchtop/recording.json                    # Benchtop's recording log (LeRobot ignores it)
```

**Parquet** is a column-based table format, read by pandas and most data tools. Camera frames are not in the
table: each camera is a video file holding many episodes back to back, and each table row finds its frame by
timestamp. The [LeRobotDataset v3 primer](../../concepts/lerobot-dataset.md) explains why.

## Open it with LeRobot

!!! question "Predict"

    The simulator gave each camera image as 128 × 128 × 3 bytes. When you index the dataset,
    `dataset[0]["observation.images.front"]`, what shape and type will you get?

**Run.** Copy the starter script into `outputs/` (keep its name: a script called `inspect.py` breaks
Python, see [Common failures](common-failures.md#importerror-cannot-import-name-hfapi)):

```bash
cp starter/tour_dataset.py outputs/tour_dataset.py
```

It opens the dataset and prints its size, robot type, statistics and task. A **feature** is one named column
that every frame of the dataset has (the joint readings, a camera, the action). Complete its three `TODO`s,
using the hints in the file: print each feature's name, type and shape; the length of every episode; and the shape,
type and value range of frame 0's front image (that is the prediction above).

??? success "The finished script (also in `solution/tour_dataset.py`)"

    ```python
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset("local/p0-reach", root="outputs/reach-teleop")
    meta = dataset.meta
    print("episodes:", meta.total_episodes, "| frames:", meta.total_frames, "| fps:", meta.fps)
    print("robot_type:", meta.robot_type)
    for name, feature in meta.features.items():
        print(f"  {name:<30} {feature['dtype']:<8} {tuple(feature['shape'])}")
    print("action names:", meta.features["action"]["names"])
    print("episode lengths:", [int(n) for n in meta.episodes["length"]])
    stats = meta.stats["observation.state"]
    print("state min:", stats["min"].round(1).tolist())
    print("state max:", stats["max"].round(1).tolist())
    frame = dataset[0]
    print("frame 0 keys:", sorted(frame))
    image = frame["observation.images.front"]
    print(
        "front image:",
        tuple(image.shape),
        image.dtype,
        "values",
        round(float(image.min()), 2),
        "to",
        round(float(image.max()), 2),
    )
    print("task:", frame["task"])
    print("video files:", sorted(str(p.relative_to(meta.root)) for p in meta.root.glob("videos/**/*.mp4")))
    ```

```bash
uv run python outputs/tour_dataset.py
```

<!-- benchtop:output reference/tour_dataset.txt -->
```text
episodes: 5 | frames: 441 | fps: 30
robot_type: so_follower
  observation.state              float32  (6,)
  observation.environment_state  float32  (7,)
  observation.images.front       video    (128, 128, 3)
  observation.images.wrist       video    (128, 128, 3)
  action                         float32  (6,)
  timestamp                      float32  (1,)
  frame_index                    int64    (1,)
  episode_index                  int64    (1,)
  index                          int64    (1,)
  task_index                     int64    (1,)
action names: ['shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', 'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos']
episode lengths: [92, 126, 70, 103, 50]
state min: [-30.6, -100.1, 57.2, -17.8, 0.7, 27.2]
state max: [22.1, -33.4, 89.9, 89.7, 2.5, 31.6]
frame 0 keys: ['action', 'episode_index', 'frame_index', 'index', 'observation.environment_state', 'observation.images.front', 'observation.images.wrist', 'observation.state', 'task', 'task_index', 'timestamp']
front image: (3, 128, 128) torch.float32 values 0.0 to 0.95
task: Touch the red sphere with the gripper tip and hold it there.
video files: ['videos/observation.images.front/chunk-000/file-000.mp4', 'videos/observation.images.wrist/chunk-000/file-000.mp4']
```

**Explain.**

- **Features** are the named columns of every frame. The simulator's `agent_pos` is stored as
  `observation.state` and its images as `observation.images.<camera>`: LeRobot's names for the same numbers.
  `action` is what was sent at that frame, with the six joint names attached.
- The image comes back as **3 × 128 × 128 `float32`**, not 128 × 128 × 3 bytes: LeRobot decodes the video,
  puts the colour channel first (the order PyTorch's image layers expect) and scales values to 0–1 (this
  frame runs from 0.0 to 0.95). Same picture, different layout. Code that expects one layout and is handed the
  other often runs without an error, which is what makes the mix-up dangerous.
- The **statistics** in `meta/stats.json` are what training uses to *normalise* inputs (rescale every
  feature to a similar range; see [Normalisation statistics](../../concepts/normalization.md)). They also
  show what the demonstrations covered: the wrist roll stayed between
  0.7° and 2.5° because nobody pressed Q or E, and the gripper between 27&nbsp;% and 32&nbsp;%, because `reach` never
  needs it. A policy trained on this data has never seen the gripper close.
- `shoulder_lift` went to −100.1°, a tenth of a degree past its −100° limit. Limits apply to **targets**; the
  **state** is measured, and a joint pressed against its stop can read slightly beyond it.
- The task instruction of frame 0 is *Touch the red sphere with the gripper tip and hold it there.* Each
  `reach` episode gets one of three phrasings, which is why `info.json` counts three tasks.

## Ask the dataset doctor

`benchtop data check` runs 17 checks (D1–D17) on a dataset and scores it out of 100. You will use it
properly in P2; for now, it is your proof that the schema is valid.

```bash
uv run benchtop data check outputs/reach-teleop
```

<!-- benchtop:output reference/data-check.txt -->
```text
Dataset doctor  outputs/reach-teleop
5 episodes · 441 frames · 30 fps · so_follower · LeRobotDataset v3.0
D11 judges coverage of the reach task's in_distribution region (from meta/benchtop/recording.json).

 Check   Name                      Status      Weight   Points lost
 ──────────────────────────────────────────────────────────────────
 D1      Schema and features       ✓ passed        20           0.0
 D2      FPS and timestamps        ✓ passed        15           0.0
 D3      Episode length outliers   ✓ passed        10           0.0
 D4      Idle frames               ✓ passed        10           0.0
 D5      Joint limits and units    ✓ passed        20           0.0
 D6      Action–state lag          ✓ passed        15           0.0
 D7      Action smoothness         ▲ warned        10           2.7
 D8      Gripper chatter           ✓ passed        10           0.0
 D9      Success labels            – skipped       15             –
 D10     Strategy consistency      – skipped       10             –
 D11     Workspace coverage        ✓ passed        10           0.0
 D12     Start-pose diversity      ✓ passed         5           0.0
 D13     Camera stability          – skipped       10             –
 D14     Exposure and blur         – skipped       10             –
 D15     Frozen frames             – skipped       10             –
 D16     Statistics sanity         ✓ passed        10           0.0
 D17     Calibration fingerprint   – skipped       10             –

Skipped (left out of the score)
 ⋮

Findings
  ▲ warning  D7 · Episodes jerkier than the rest
    Episode 2
    episode 2 is much jerkier than the others: jitter index up to 0.132 against a median below 0.005 (the
    others are smooth).
    ⋮

✓ Score 97/100: 0 errors, 1 warning, 0 info. Passes --fail-on error.
```

**Explain.** No errors, so the dataset is valid; that is the Pass condition. One **warning**: episode 2's
actions jitter more than the others'. A warning costs points but never fails a dataset, and 97 is above the
Distinction bar of 90. Checks are **skipped**, not failed, when the dataset cannot answer them: five episodes
are too few to compare strategies (D10) or calibrations (D17), the dataset has no success-label
column (D9), and the camera checks D13–D15 only run when frames are decoded (`benchtop data check --video`). The lines marked ⋮ are cut
here; the full output gives the reason for each skip and a *Fix:* line for each finding. If your
score is below 90, the findings say which episodes to look at, and re-recording a shaky one is a good habit.

!!! tip "Watch it"

    Open `videos/observation.images.front/chunk-000/file-000.mp4` in any video player: all five episodes play
    back to back, 441&nbsp;frames at 30&nbsp;fps, about 15&nbsp;s.

**Answer now:** quiz questions 8 and 9. Next: [Replay an episode with LeRobot](06-replay-an-episode.md).
