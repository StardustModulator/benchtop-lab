---
title: "P2 · 1. Demonstrations from the expert"
description: Record 100 successful pick-and-place demonstrations with the task's scripted expert, on training seeds only, and see how uniform a machine's demonstrations are.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 1 of 7
{ .eyebrow }

# Demonstrations from the expert

The fastest way to get a hundred good demonstrations is to have a program make them. This chapter records the
dataset you hand in for Pass, and shows what a machine's demonstrations look like, so that you can compare
your own with them in chapter 3.
{ .lead }

## The task

`pick_place` asks the arm to pick up a 3&nbsp;cm red cube and put it in an open-top box. Every episode puts
the box and the cube at new random spots of the **training region**, a slice of the table in front of the
arm (between 17 and 27&nbsp;cm from its base, up to 45° either side), and turns both by random angles. The
episode succeeds when the whole cube rests inside the box and the arm no longer touches it.

```bash
uv run benchtop envs show pick_place
```

prints the full description: the stages (reach → grasp → transport → place → release), the 15&nbsp;s time
limit, the observation and action, and the regions.

## The scripted expert

A **scripted expert** is a hand-written program that solves the task. It cheats in a useful way: it reads
the exact positions of the cube and the box from the simulator (*privileged information* that a policy with
only cameras and joint angles will not have), plans a path through the five stages, and sends joint targets
along it. In P1 you write one for `pick_lift`; here you use the one Benchtop Lab ships for `pick_place`.

Each episode starts from a numbered **seed**, which fixes where the cube and the box are. Seeds are split:
the **train** seeds (0 and up) are for demonstrations and training, and the **exam** seeds the grader uses
are never handed out, so a policy cannot have seen its exam layouts. `benchtop demo` only uses train seeds,
and by default it keeps only the episodes that succeed.

## Record 100 episodes

!!! question "Predict"

    1. The expert is a careful program. How many seeds will it need to try to save 100 successful episodes?
    2. Each episode is a list of frames at 30 per second. Will the 100 episodes all have about the same
       length, or will some be twice as long as others?

**Run.**

```bash
uv run benchtop demo pick_place --episodes 100 --cameras none --out outputs/pick_place-expert
```

```text
benchtop demo · pick_place
  Dataset   outputs/pick_place-expert (local/pick_place-demo)
  Episodes  100 · successful episodes only
  Seeds     train 0–209, at most 210 tried
  Cameras   none (state-only dataset)
  Region    in_distribution
  seed      0  success       260 frames  saved  1/100
  seed      1  success       260 frames  saved  2/100
  seed      2  success       260 frames  saved  3/100
  seed      3  success       260 frames  saved  4/100
  seed      4  success       260 frames  saved  5/100
  seed      5  success       259 frames  saved  6/100
  ⋮
  seed     99  success       260 frames  saved  100/100
✓ Saved 100 episodes (25,993 frames) to outputs/pick_place-expert
  Seeds tried  100
  Successful   100 of the saved episodes
  Left out     0 timed out · 0 expert errors
  Train        lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false --dataset.repo_id=local/pick_place-demo --dataset.root=outputs/pick_place-expert --output_dir=outputs/train/pick_place-expert-act
```

It took roughly a minute (not timed precisely) on the 8-core CPU machine this lesson was recorded on.

**Explain.**

- **100 seeds for 100 episodes.** On these seeds the expert never failed. The command still allows up to
  210 tries, because experts do fail on hard layouts (a cube pressed against the box wall, say), and a
  failed episode is left out rather than saved. Leaving failures out is the first quality rule of a
  dataset: a policy copies whatever it is shown, failures included.
- **The lengths hardly vary.** Counting them gives 93 episodes of 260 frames and 7 of 259:

    ```python
    import pandas as pd

    episodes = pd.read_parquet("outputs/pick_place-expert/meta/episodes")
    print(episodes["length"].value_counts().to_dict())  # {260: 93, 259: 7}
    ```

    The expert spends the same time on every stage whatever the layout, so every episode lasts
    about 8.7&nbsp;s (260 frames at 30&nbsp;fps). No person demonstrates like that. That uniformity is a
    strength (the data never contradicts itself) and a weakness (it never shows the arm recovering from a
    mistake, because the expert makes none). P3 comes back to the second half.
- **No cameras.** `--cameras none` records a **state-only** dataset: joint angles, actions and the
  objects' poses, but no images. Rendering two cameras is what makes recording slow (without a GPU, an
  estimated two hours for this dataset at P0's measured 0.3&nbsp;s a step, against one minute), and P3
  trains its first policies from state. All of P2 is state-only; you record cameras in P4, where a policy first has to see.
- The last line is a hint for later: the `lerobot-train` command that would train ACT (a policy you meet in P3) on
  this dataset. Do not run it yet.

## A first look from the doctor

The **dataset doctor**, `benchtop data check`, runs 17 checks (D1–D17) on a dataset and scores it out of
100. You met it in P0; chapter 6 goes through every check.

```bash
uv run benchtop data check outputs/pick_place-expert
```

```text
✓ Score 100/100: 0 errors, 0 warnings, 0 info. Passes --fail-on error.
```

(The full output first lists each check; four were skipped: the camera checks D13–D15, because there are no
cameras, and D9, because the dataset has no success-label column.) That is two of the Pass bars on this dataset, a
score ≥ 90 and no errors, met by the expert's own data; its workspace coverage is chapter 4.

**You keep:** `outputs/pick_place-expert/`, the dataset you hand in for Pass. Next:
[Inside a LeRobotDataset](02-inside-a-lerobotdataset.md).
