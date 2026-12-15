---
title: "P3 · 1. Demonstrations and what the policy sees"
description: Record 400 noise-injected pick_place demonstrations with the scripted expert, see behaviour cloning as supervised learning on them, and read the normalisation statistics the policy will be trained with.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 1 of 8
{ .eyebrow }

# Demonstrations and what the policy sees

A policy learned by imitation is only as good as the examples it copies. In this chapter you record 400
demonstrations of `pick_place` with Benchtop Lab's scripted expert, and look at the numbers a policy will
actually be trained on.
{ .lead }

Three words carry this whole project. A **policy** is the function, here a neural network, that maps what
the robot observes to the action it sends next. An **episode** is one attempt at the task from a fresh
start, and a **frame** is one control step of it, 1/30 of a second.

## The task and the expert

In `pick_place` the SO-101 (the six-joint, open-source robot arm of P0) must pick up a red cube and put it
in a box; both start at random positions on the table. An episode succeeds on the first frame where the cube rests inside the box, released, and fails after
450 frames (15&nbsp;seconds at 30&nbsp;fps) otherwise.

The **scripted expert** (P1 builds one like it) plans the grasp from the true cube and box poses and
moves the arm there with inverse kinematics (computing the joint angles that put the gripper at a given
position). It is not a learner: it reads the simulator's state directly.
That is why P3's policies get the same information, the object poses, through `observation.environment_state`;
learning to *see* the cube is P4's job.

## Behaviour cloning in one paragraph

**Behaviour cloning** (BC) treats every recorded frame as one supervised example: the input is what the robot
observed, the target is the action the expert sent. Training fits a network that predicts the target from the
input, exactly like fitting any regression model. Nothing in that recipe knows that the frames come from
episodes or that the policy will later act on its own: hold on to that thought until chapter 4. The
[behaviour cloning primer](../../concepts/behaviour-cloning.md) has the details.

## Record the demonstrations

!!! info "A few minutes of computing"

    The expert records about two episodes a second on one core; 400 took under 3&nbsp;minutes here.

```bash
uv run benchtop demo pick_place --cameras none --episodes 400 --noise 1.0 \
  --max-attempts 1000 --out outputs/demos-noise --repo-id local/pick_place-noise-400
```

- `--cameras none` records no images: P3's policies use joint state and object poses only, and a state-only
  dataset is small and fast to train on.
- `--noise 1.0` is the important flag. While recording, the arm executes the expert's target plus a small,
  smooth random push of about 1° per arm joint, while the dataset keeps the expert's *clean* targets. The
  arm's position controller (the simulated motor loop that drives each joint towards its commanded angle)
  pulls the pushed arm back towards each target, so the dataset pairs slightly wrong states with actions
  that lead back to the expert's path: it shows the policy how to recover from small mistakes. Chapter 4 explains why that matters so much.
- `--max-attempts 1000`: the expert plans its whole motion once, at the start, and does not replan, so a
  push that spoils the grasp makes the episode time out. Failed episodes are left out, so the expert needs
  more than 400 seeds to keep 400.

The run prints one line per seed and a summary (trimmed):

```text
benchtop demo · pick_place
  Dataset   outputs/demos-noise (local/pick_place-noise-400)
  Episodes  400 · successful episodes only
  Seeds     train 0–999, at most 1,000 tried
  Cameras   none (state-only dataset)
  Region    in_distribution
  seed      0  success       264 frames  saved  1/400
  seed      1  success       260 frames  saved  2/400
  …
  seed    460  success       267 frames  saved  400/400
✓ Saved 400 episodes (104,548 frames) to outputs/demos-noise
  Seeds tried  461
  Successful   400 of the saved episodes
  Left out     61 timed out (this run: seeds 9, 20, 23, 37, 38, 41, 44, 45, …) · 0 expert errors
```

A **seed** is the number that fixes an episode's random start, here where the cube and the box are. The
seeds come from the `train` split (the set of seeds reserved for making training data), which never overlaps the seeds you will be graded on. With the same
versions of Benchtop Lab and MuJoCo your numbers should match these exactly, since the expert and the pushes
are seeded per episode; the reference run (2&nbsp;min 49&nbsp;s here) and the statistics below are recorded in
[`baselines/calibration/p3-lesson.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-lesson.json).

## What one frame holds

Each of the 104,548 frames is one training example. Its input is two vectors, and its target is one:

| Feature | Shape | What it holds |
| --- | --- | --- |
| `observation.state` | 6 | the six joint positions, in degrees (gripper 0 closed, 100 open) |
| `observation.environment_state` | 14 | the cube's and the box's position (x, y, z in metres) and orientation (a quaternion w, x, y, z: four numbers that encode a 3D rotation) |
| `action` | 6 | the six joint targets the expert sent at this frame |

## Read the normalisation statistics

Before training, LeRobot rescales the inputs and targets with the mean and standard deviation of the whole
dataset (every one of them for the MLP; for ACT, chapter 5 adds a flag so the object poses are included), stored in `meta/stats.json` (see [Normalization statistics](../../concepts/normalization.md)). Save
this as `show_stats.py` in the project folder and run it:

```python
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

meta = Path("outputs/demos-noise/meta")
stats = json.loads((meta / "stats.json").read_text())
names = json.loads((meta / "info.json").read_text())["features"]
for key in ("observation.state", "observation.environment_state"):
    print(key)
    for name, mean, std in zip(names[key]["names"], stats[key]["mean"], stats[key]["std"]):
        print(f"  {name:18} mean {mean:9.3f}   std {std:8.3f}")
```

!!! question "Predict"

    Which feature do you expect to have the largest standard deviation, and is there any feature whose
    standard deviation is zero?

```console
$ uv run python show_stats.py
observation.state
  shoulder_pan.pos   mean     0.652   std   29.934
  shoulder_lift.pos  mean    -8.991   std   19.385
  elbow_flex.pos     mean    20.365   std   18.937
  wrist_flex.pos     mean    73.906   std   13.046
  wrist_roll.pos     mean     2.273   std   28.017
  gripper.pos        mean    29.086   std   14.447
observation.environment_state
  cube.x             mean     0.200   std    0.033
  cube.y             mean    -0.002   std    0.097
  cube.z             mean     0.034   std    0.021
  cube.qw            mean     0.601   std    0.352
  cube.qx            mean     0.006   std    0.097
  cube.qy            mean    -0.020   std    0.114
  cube.qz            mean    -0.051   std    0.700
  box.x              mean     0.200   std    0.033
  box.y              mean    -0.011   std    0.097
  box.z              mean     0.015   std    0.000
  box.qw             mean     0.975   std    0.022
  box.qx             mean     0.000   std    0.000
  box.qy             mean     0.000   std    0.000
  box.qz             mean    -0.003   std    0.222
```

??? example "Explain"

    The joints swing by tens of degrees (`shoulder_pan` most, because the cube can be left or right of the
    robot), while positions move by centimetres: raw, they differ in scale by a factor of several hundred to a thousand,
    which is why everything is normalised. `box.z` really is constant: the box always sits on the table, so
    its standard deviation is exactly 0, and so are those of `box.qx` and `box.qy` (the box only turns about
    the vertical axis). A constant feature carries no information and normalises to 0 in every frame.
    The [normalisation primer](../../concepts/normalization.md#the-feature-that-never-moves) shows what
    would happen if it ever changed.

Keep `outputs/demos-noise/`: both policies train on it.
