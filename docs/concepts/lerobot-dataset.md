---
title: LeRobotDataset v3
description: How LeRobot stores robot demonstrations, episodes, frames, features, statistics and camera video, in version 3 of its dataset format, and why it is laid out that way.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Concepts · Primer
{ .eyebrow }

# LeRobotDataset v3

A **LeRobotDataset** is LeRobot's format for recorded robot data: what the robot observed and the action it
was sent, 30 times a second, for every episode. Every dataset you record, train on or check in Benchtop Lab
is one. Version 3 (`codebase_version: v3.0` in `meta/info.json`) is the one LeRobot 0.7 writes.
{ .lead }

## Episodes, frames and features

- An **episode** is one attempt at a task, from reset to its end.
- A **frame** is one control step of an episode: one row of numbers plus one image per camera.
- A **feature** is a named column of every frame, with a type and a shape: `observation.state` (float32, 6),
  `action` (float32, 6), `observation.images.front` (video, height × width × 3), and bookkeeping columns
  such as `timestamp`, `frame_index`, `episode_index` and `task_index`.

## On disk

```text
meta/info.json          # features, fps, robot_type, counts, path templates
meta/stats.json         # per-feature min, max, mean, std
meta/tasks.parquet      # the language instructions
meta/episodes/…parquet  # one row per episode: length, task, where its rows and video segments are
data/chunk-000/file-000.parquet                   # the frames, many episodes per file
videos/<camera feature>/chunk-000/file-000.mp4    # each camera, many episodes per file
```

Numbers live in **Parquet**, a compressed column-based table format that pandas and most data tools read.
Images live in **MP4 video**, which compresses a stream of similar frames far better than one image file per
frame: the five-episode `reach` dataset of [P0](../projects/p0_setup/05-look-inside-the-dataset.md), 441
frames from two cameras, is about 0.8&nbsp;MB in all. Version 3 packs many episodes into each file and finds an
episode's frames through `meta/episodes/`, so a dataset of thousands of episodes is a few large files rather
than thousands of small ones, which matters when it is streamed from the Hugging Face Hub.

## Reading one

```python
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset("local/p0-reach", root="outputs/reach-teleop")
frame = dataset[0]
```

`frame` is a dictionary with one entry per feature. Numeric features come back as PyTorch tensors; camera
features are decoded from the video into float32 tensors in channel-first order, `(3, H, W)`, with values
between 0 and 1. The **statistics** in `meta/stats.json` are what a policy uses to *normalise* its inputs, so
a dataset whose statistics are wrong trains a policy that is wrong in the same way.

## Checking one

`benchtop data check <folder>` runs the [dataset doctor](../reference/dataset-doctor.md): 17 checks of
structure, timing, units, smoothness, coverage and images, and a score out of 100. P2 teaches what each check
means; P0 uses it as a quick proof that a dataset is valid.

## Further reading

- [Record demonstrations](../guides/demonstrations.md) writes these datasets from a scripted expert.
- The [LeRobot documentation](https://huggingface.co/docs/lerobot) describes the format in full.
