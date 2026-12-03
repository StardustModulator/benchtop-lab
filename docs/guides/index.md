---
title: Guides
description: Task-focused guides for running Benchtop Lab on cloud notebooks and real hardware.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Guides

Guides answer "how do I…?" for one concrete job. They are written alongside the features they describe, so this
list fills in as the milestones land.
{ .lead }

| Guide | What it covers | Arrives in |
| --- | --- | --- |
| [Record demonstrations](demonstrations.md) | `benchtop demo`: scripted-expert datasets in LeRobotDataset v3, resuming, and training ACT on them | M3 (available) |
| [Teleoperate the arm](teleop.md) | `benchtop teleop`: keyboard and gamepad control of the simulated arm, recording datasets, key scripts, and a real leader arm through LeRobot | M3 (available) |
| [Grade a project](grading.md) | `benchtop grade`: grading on exam seeds, comparing two policies, practice runs, resuming and `--verify` | M4 (available) |
| [Batch grading](batch-grading.md) | `benchtop grade --batch` in the grader container: no network, read-only submissions, pickles refused | M4 (available) |
| [LeRobot commands](lerobot-commands.md) | Exporting a task as an EnvHub folder, `lerobot-eval`, and the task as a sim robot with `lerobot-record` | M1 (available) |
| [The official SO-101 Space](official-space.md) | What Benchtop shares with LeRobot's `so101-tabletop-mujoco` Space, what differs, and the options that match it | M2 (available) |
| Troubleshooting | Reading `benchtop doctor` output and fixing rendering, ffmpeg and PyTorch problems | M0 |
| Free cloud GPUs | Running the vision projects on Kaggle and Colab | M6 |
| Real SO-101 | Calibration check, sim-twin teleoperation and the real-robot evaluation protocol | M9 |

Until a guide exists, the [issue tracker](https://github.com/StardustModulator/benchtop-lab/issues) is the place
to ask.
