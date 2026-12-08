---
title: "P5 · 1. Two ways around the wall"
description: The obstacle_place task, a scripted expert that goes around the wall's left or right end on a fair coin, recording 20 two-route demonstrations, and the dataset doctor finding the two strategies in them.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Chapter 1
{ .eyebrow }

# Two ways around the wall

Every task so far had one right way to do it. This one has two, equally good, and the demonstrations use
both. That single change is what this project is about.
{ .lead }

## The task: `obstacle_place`

A 3&nbsp;cm red cube sits on the table in front of a wall, 12&nbsp;cm long, 1&nbsp;cm thick and 5&nbsp;cm
tall; the green goal circle (4.5&nbsp;cm radius) is on the wall's far side. The straight line from the cube to
the goal runs through the wall, so the arm must pick the cube up and carry it around one end. Both ends are
about the same distance away. Each episode moves the wall, the cube and the goal a little (the seed decides
where), but the picture is always the same: cube, wall, goal, in a line away from the arm.

An episode **succeeds** when the cube went around one end of the wall and is resting inside the goal circle
with no part of the arm touching it. Lifting the cube over the wall, or pushing it through, does not count: the
task only accepts a cube that went around an end (route `left` or `right`, below), so going around is the only
way to succeed. The task also reports, every step:

- `route`: which end the cube went around, `left` (the end on the arm's left), `right`, or `none` (it is
  still on the arm's side, or crossed over or through the wall);
- `collisions_with_obstacle`: how many control steps so far ended with the arm or the cube touching the wall.

These two numbers are what this project measures, besides success.

## Where the two modes come from

Benchtop Lab's scripted expert for this task carries the cube around one end. Which end is decided by a **fair coin
that never looks at the scene**: episodes are paired by seed (0 with 1, 2 with 3, …), a coin seeded by the
pair picks the route of the even seed, and the odd seed takes the other. So over any run of seeds the
demonstrations split half and half, and nothing in the observation (the cube, the wall, the goal, the arm)
tells you which way a given demonstration went.

That last point matters. In P3 the right action was, in principle, a function of the observation: the same
picture always called for the same move. Here it is not. At the moment the arm has lifted the cube, the same
observation was followed by "go left" in half the demonstrations and "go right" in the other half. The
distribution of the right action, given the observation, has two separate peaks. That is what a
**multimodal action distribution** is (the [multimodal demonstrations](../../concepts/multimodal-actions.md)
primer has the definition and more examples), and each peak is a **mode**.

## Record 20 demonstrations

Twenty demonstrations are enough to look at; the notebook in chapter&nbsp;5 records 200 for training. These
are state-only, like P3's: with no cameras to render, recording is quick.

!!! question "Predict"

    The expert keeps only successful episodes. How many of the 20 do you expect to go left? And will the
    demonstrations that go left be longer or shorter, in frames, than those that go right?

**Run.**

```bash
uv run benchtop demo obstacle_place --cameras none --episodes 20 --out outputs/data/demos
```

<!-- benchtop:output reference/demo.txt -->
```text
benchtop demo · obstacle_place
  Dataset   outputs/data/demos (local/obstacle_place-demo)
  Episodes  20 · successful episodes only
  Seeds     train 0–49, at most 50 tried
  Cameras   none (state-only dataset)
  Region    in_distribution
  seed      0  success       291 frames  saved  1/20
  seed      1  success       291 frames  saved  2/20
⋮
  seed     19  success       291 frames  saved  20/20
✓ Saved 20 episodes (5,810 frames) to outputs/data/demos
  Seeds tried  20
  Successful   20 of the saved episodes
  Left out     0 timed out · 0 expert errors
  Routes       left 10 · right 10
```

**Explain.** Every seed succeeded, so the expert needed exactly 20 seeds, and the routes split exactly 10 and
10, as the paired coin guarantees. Every episode is 290 or 291 frames, about 9.7&nbsp;seconds: going left or
right takes the same time, so the length of a demonstration does not give its route away either.

## Ask the dataset doctor

In P0 you met the dataset doctor, `benchtop data check`, which reports what in a dataset would hurt a policy
trained on it. Its check **D10, strategy consistency**, compares the shape of every episode's arm path with
every other's (by *dynamic time warping*, which lines up two paths that do the same thing at slightly
different speeds) and looks for groups.

!!! question "Predict"

    D10 warns when the episodes fall into well-separated groups. Will it find two groups here, or will the
    two routes look alike to it, since every episode starts and ends the same way (grasp the cube, set it
    down in the goal)?

**Run.**

```bash
uv run benchtop data check outputs/data/demos
```

<!-- benchtop:output reference/doctor.txt -->
```text
Dataset doctor  outputs/data/demos
20 episodes · 5,810 frames · 30 fps · so_follower · LeRobotDataset v3.0
⋮
 D10     Strategy consistency      ▲ warned        10           3.9
⋮
  ▲ warning  D10 · Episodes follow 2 different strategies
    Episodes 1, 3, 5, 7, 8, 11, 12, 15, 16, 18
    Compared by dynamic time warping, the shapes of the arm paths (action) of all 20 episodes fall into 2
    well-separated groups of 10 and 10 episodes. The closest episodes of different groups are 3.3 times
    further apart than neighbouring episodes usually are (27.3° per point against 8.4°). The first group
⋮
    groups bend apart most in wrist_roll.pos, by up to 83.6°. A policy that represents one way of acting may
    average the strategies into a path that follows neither.
    Fix: watch the typical episodes (10 and 8). If only one strategy is intended, re-record or delete the
⋮
    15, 16, 18]". If several are intended (going round an obstacle either way, say), keep them, record enough
    of each, and train a policy that can represent several modes, such as Diffusion Policy or ACT with its
    variational encoder. Groups can also come from objects placed in a few separate spots (see D11).
⋮
✓ Score 96/100: 0 errors, 1 warning, 3 info. Passes --fail-on error.
```

**Explain.** D10 found the two routes without being told they exist: two groups of exactly 10, and the
nearest pair of episodes from different groups is 3.3 times further apart than neighbours within a group.
Notice that the groups are not "even seeds" and "odd seeds": the coin of each pair decides which seed of the
pair goes left. The doctor's fix line names the choice you face. If only one strategy was intended, delete
the other group. Here both are intended, so you keep them and need a policy that can represent more than one
way of acting. Its warning, *may average the strategies into a path that follows neither*, is the subject of
chapter&nbsp;2.

The three `info` findings under D11 are about where the cube, the wall and the goal start; the doctor
cannot judge their coverage without being told the intended area, and they do not affect this project.

**You keep:** `outputs/data/demos`, 20 demonstrations, 10 each way.
