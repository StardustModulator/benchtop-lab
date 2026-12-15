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
| [Fresh-machine check](fresh-machine.md) | The nightly run that installs on a clean Ubuntu image and a macOS runner, times the quickstart to the first graded result and works through P0–P3 | M10 (available) |
| [LeRobot commands](lerobot-commands.md) | Exporting a task as an EnvHub folder, `lerobot-eval`, and the task as a sim robot with `lerobot-record` | M1 (available) |
| [The official SO-101 Space](official-space.md) | What Benchtop shares with LeRobot's `so101-tabletop-mujoco` Space, what differs, and the options that match it | M2 (available) |
| Troubleshooting | Reading `benchtop doctor` output and fixing rendering, ffmpeg and PyTorch problems | M10 (planned; until then, `benchtop doctor` and the common-failures notes in each project's lesson) |
| [Free cloud GPUs](gpu-notebooks.md) | The P4–P6 notebooks on a free Kaggle or Colab T4: fp16 on a T4, the 16 GB check, the CPU dry run and the run's record | M6 (available) |
| [Print the grid mat](grid-mat.md) | `benchtop real mat`: printing the mat on A3, Tabloid, A4 or Letter, checking its scale and placing the arm on it | M9 (available) |
| [Cameras and lighting](camera-and-lighting.md) | Placing the front and wrist cameras where the simulator's are, checking the view with the mat's markers, steady light | M9 (available) |
| [Safety with a real arm](real-arm-safety.md) | The emergency stop, pinch points, a clear workspace, LeRobot's speed limit and the order in which to trust a policy | M9 (available) |

Until a guide exists, the [issue tracker](https://github.com/StardustModulator/benchtop-lab/issues) is the place
to ask.
