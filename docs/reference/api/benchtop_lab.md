---
title: benchtop_lab
description: API reference for the benchtop_lab package (command line and console theme).
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# `benchtop_lab`

::: benchtop_lab
    options:
      show_root_heading: false

::: benchtop_lab.cli

::: benchtop_lab.console

## Expert reports

`benchtop envs expert-report` runs a task's scripted expert on a run of seeds. `expert_run` plays the episodes and replays chosen seeds into videos; `expert_report` holds the episodes and their summaries (stage funnel, routes, metric spreads, JSON); `expert_present` prints them.

::: benchtop_lab.envs.expert_run
    options:
      heading_level: 3

::: benchtop_lab.envs.expert_report
    options:
      heading_level: 3

::: benchtop_lab.envs.expert_present
    options:
      heading_level: 3

## Teleoperation

`benchtop teleop` reads the keyboard (or a gamepad) and records through the same writer as `benchtop demo`.
`inputs` reads the devices and key scripts; `record` runs the ready → recording loop and the dataset;
`leader` builds the LeRobot commands for a real SO-101 leader arm.

::: benchtop_lab.teleop.inputs
    options:
      heading_level: 3

::: benchtop_lab.teleop.record
    options:
      heading_level: 3

::: benchtop_lab.teleop.loop
    options:
      heading_level: 3

::: benchtop_lab.teleop.leader
    options:
      heading_level: 3
