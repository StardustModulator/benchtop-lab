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

Milestones M0–M7 and M9 are built, M8 (projects P5–P7) is being finished, and M10 (hardening and the v1.0
release) is in progress. This table is the honest
state of each piece.

| Piece | State | Arrived in |
| --- | --- | --- |
| `benchtop` command line and `benchtop doctor` (checks your machine) | Available | M0 |
| SO-101 model, simulated tasks and perturbations (MuJoCo) | Available | M1–M2 |
| Scripted experts, teleoperation, demonstration datasets | Available | M3 |
| Grader and report cards (`benchtop grade`) | Available | M4 |
| Dataset doctor (`benchtop data check`) | Available | M5 |
| Reference baselines and grade thresholds | Available; the GPU projects' bars are provisional until a GPU reference run | M6 |
| Projects P0–P7: lessons and rubrics | Available; P4–P6 train on free cloud GPUs, and no GPU reference run is recorded yet | M7–M8 |
| Projects P0–P7: starter code, solutions, end-to-end grading | P0–P4 and P6 complete (P4 and P6 verified at dry-run size until a GPU run); P5 and P7 are being finished ([Progress](../PROGRESS.md)) | M7–M8 |
| P8, the real-arm capstone (optional, needs an SO-101) | Available; its bars are provisional until a real-arm reference run | M9 |
| Fresh-machine check, v1.0 release | In progress | M10 |

The [milestone plan](../MILESTONES.md) has the full schedule, and [Progress](../PROGRESS.md) is updated after
every build session.

## Your first ten minutes

1. [Install the repository from source](install.md) and get your first graded result: a report card for the
   built-in scripted expert, minutes after the downloads finish.
2. Read the [SO-101 conventions](conventions.md). Every dataset, policy and task on this site uses them.
3. Skim the [project list](../projects/index.md) to see where the course is heading.
