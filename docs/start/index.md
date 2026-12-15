---
title: Start here
description: What Benchtop Lab is, who it is for, and what works today.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Start here

Benchtop Lab teaches robot learning through nine graded projects on the SO-101, a low-cost six-joint arm. Each
project has learning objectives, starter code and an auto-grader. The work happens in simulation first, so you
can begin without hardware.
{ .lead }

## Who it is for

- **Machine-learning and software engineers moving into robotics**, who know PyTorch but not joint spaces,
  calibration or action chunking.
- **Robotics students** who want a measured project beyond coursework.
- **SO-101 owners** who built the kit and cannot get a policy to work reliably.
- **Instructors and clubs** who want a free lab sequence with automatic grading.

You need Python and basic PyTorch. You do not need a robot, a GPU or earlier robotics experience.

## What works today

Milestones M0–M9 are done and M10 (hardening and the v1.0 release) is in progress. This table is the honest
state of each piece on 16 December 2026.

| Piece | State | Arrived in |
| --- | --- | --- |
| Repository, packaging, quality gate, continuous integration and this site | Available | M0 |
| `benchtop` command line and `benchtop doctor` (checks your machine) | Available | M0 |
| SO-101 model, [seven simulated tasks](../reference/tasks/index.md), perturbation suites and LeRobot EnvHub exports | Available | M1–M2 |
| Scripted experts, [teleoperation](../guides/teleop.md) and [demonstration data](../guides/demonstrations.md) | Available | M3 |
| [Grader and report cards](../guides/grading.md) (`benchtop grade`) | Available | M4 |
| [Dataset doctor](../reference/dataset-doctor.md) (`benchtop data check`) | Available | M5 |
| Reference datasets, [training recipes](../reference/training-recipes.md) and grade thresholds | Available; the GPU projects' bars are provisional until a GPU reference run | M6 |
| Projects P0–P7: lessons, rubrics, starter code, solutions and end-to-end grading | Available; P4–P6 train on free cloud GPUs and their bars are provisional until a GPU reference run; P7's restore bar is not yet measured | M7–M8 |
| P8, the real-arm capstone (optional, needs an SO-101) | Available; its bars are provisional until a real-arm reference run | M9 |
| [Fresh-machine check](../guides/fresh-machine.md) on clean Ubuntu and macOS | Available | M10 |
| `pip install` from PyPI and a v1.0 release | Planned, if the owner approves publishing | M10 |

The [milestone plan](../MILESTONES.md) has the full schedule, and [Progress](../PROGRESS.md) is updated after
every build session.

## Your first ten minutes

1. [Install the repository from source](install.md) and get your first graded result: a report card for the
   built-in scripted expert, minutes after the downloads finish.
2. Read the [SO-101 conventions](conventions.md). Every dataset, policy and task on this site uses them.
3. Skim the [project list](../projects/index.md) to see where the course is heading.
4. Begin with [P0 · Setup and tour](../projects/p0_setup/index.md).
