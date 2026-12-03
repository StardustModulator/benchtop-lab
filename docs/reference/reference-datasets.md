---
title: Reference datasets
description: Benchtop Lab's reference datasets, scripted-expert demonstrations of all seven tasks with their cards and dataset doctor reports, how to build them on your machine and how to use them.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Reference datasets

A reference dataset is a set of demonstrations recorded by a task's scripted expert, checked by the dataset
doctor, and described by a card. There is one for each of the seven tasks. They are the yardstick for your own
recordings: when your dataset and the reference score differently in the doctor, the difference is in your
data.
{ .lead }

Four terms carry this page:

- A **scripted expert** is a hand-written controller that solves a task from the simulator's true object
  poses (see [Record demonstrations](../guides/demonstrations.md)).
- A **seed** decides an episode's starting state. Reference datasets use each task's `train` seeds from 0, so
  the `val` and `exam` seeds that grading uses stay unseen.
- The **doctor score** is the dataset doctor's 0 to 100 verdict ([how it is computed](dataset-doctor.md)).
- A **dataset card** is the `README.md` of a dataset: what is in it, how it was made, its licence and its
  limits. Each card starts with the front matter the Hugging Face Hub reads.

## The datasets

<!-- reference-datasets:start -->
<!-- reference-datasets:end -->

PENDING-RESULTS

## What is in each one

Every dataset is a LeRobotDataset v3 that `lerobot-train` reads, recorded with the same recipe:

| Recipe | |
| --- | --- |
| Episodes | 30 successful episodes per task, from `train` seed 0 on; seeds where the expert did not succeed are left out and listed in the card |
| Robot | SO-101 follower (`so_follower`), joint positions in degrees, gripper 0 (closed) to 100 (open) |
| Rate | 30 frames per second; one action per frame, the joint targets the expert sent |
| State | `observation.state`: the six joint positions |
| Environment state | `observation.environment_state`: each object's position (metres) and orientation (quaternion) |
| Cameras | `front` and `wrist`, 128 × 128 RGB, stored as MP4 video (AV1) |
| Start region | `in_distribution`, the task's training region |
| Success labels | `meta/benchtop/annotations.json`, from the simulator's success check, so the doctor's D9 runs |
| Recording log | `meta/benchtop/recording.json`: every episode's seed, starting joints and object poses, outcome and metrics |

## Build them

The datasets are built on your machine from a source install ([Install from source](../start/install.md)),
from the repository root:

```bash
uv run python tools/reference_datasets.py build
```

PENDING-BUILD

The command records each task with `benchtop demo`'s recorder into `outputs/benchtop/reference/<task>`,
labels each episode's success, runs the doctor exactly as the card shows, and fails if any dataset scores
below 95. Name tasks to build only those (`... build pick_place stack`). An interrupted build keeps every
saved checkpoint and resumes when you run it again.

To check that your build holds the same data as ours, compare digests of the state, environment-state and
action columns with the manifest:

```bash
uv run python tools/reference_datasets.py verify
```

The simulator is deterministic, so the same software on the same kind of machine gives the same digest;
another processor or operating system can differ in the last bits of the physics, which `verify` reports
as a different digest even though the data are equally good. The videos are not part of the digest.

## Use them

Load one in Python with LeRobot:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("local/pick_place-reference", root="outputs/benchtop/reference/pick_place")
```

Train on one (here ACT on the CPU; the card of each dataset has its own command):

```bash
lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false \
  --dataset.repo_id=local/pick_place-reference --dataset.root=outputs/benchtop/reference/pick_place \
  --output_dir=outputs/train/pick_place-reference-act
```

Compare one with your own recording by running the doctor on both:

```bash
uv run benchtop data check outputs/benchtop/reference/pick_place --video \
  --annotations outputs/benchtop/reference/pick_place/meta/benchtop/annotations.json
uv run benchtop data check outputs/benchtop/demos/pick_place --video
```

## Why they are not on the Hugging Face Hub

Publishing datasets needs a Hugging Face organisation for Benchtop Lab, which is the project owner's
decision (D3 in the [progress log](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/PROGRESS.md)).
Until then nothing is uploaded: the cards already carry the Hub's front matter (licence, task category,
tags, data files), so publishing later is an upload, not a rewrite. Their LeRobot `repo_id` is
`local/<task>-reference`.

## Licence

The datasets and their cards are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the
code that builds them is Apache-2.0. The arm in the images is MuJoCo Menagerie's SO-101 model (Apache-2.0),
derived from TheRobotStudio's SO-ARM100.
