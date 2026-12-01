---
title: Tasks
description: The Benchtop Lab task suite for the SO-101 arm in MuJoCo, with one generated card per task.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Tasks

Every task is a MuJoCo scene with the SO-101 arm, a success check that cannot be faked, ordered stages and
per-episode metrics. Each card below is generated from the task's code when the site is built: the description
is the task's own documentation, and the observations, actions, metrics and workspace regions are read from a
real environment, so a card cannot drift from what `benchtop_sim` runs.
{ .lead }

<!-- benchtop:task-index -->

All tasks share the SO-101 conventions (joint names, degrees, the gripper from 0 closed to 100 open, absolute
joint targets at 30 fps; see [SO-101 conventions](../../start/conventions.md)). An episode ends on the first
step whose full success condition holds, including any hold or resting window, and `info["is_success"]` is
reported on every step. More tasks join the suite as they are built.
