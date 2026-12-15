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

## Project checkers

A project whose rubric has `checks` and whose files can be read safely (P0, P2, P3, P7, P8) has a checker
that measures those checks from the learner's files (P0: the doctor report, the dataset, the quiz answers, the
replay log; P2: both datasets, re-checked by the doctor, and the diagnosis, marked against the problems the
exam's seed plants; P3: the scaling experiment's grades, checkpoints, datasets and predictions; P7: the
diagnosis sheet, marked against the answer key of its seed; P8: the calibration report, the real dataset
re-checked by the doctor, the real-evaluation log and the simulator grade) instead of reading a hand-written
`checks.json`. Those files are still the learner's own, so this raises the cost of misreporting rather than
ruling it out: like the quiz key, it runs on the honour system (ADR-053, [Grade your work](../../guides/grading.md)).

::: benchtop_lab.checkers
    options:
      heading_level: 3

::: benchtop_lab.checkers.p0_setup
    options:
      heading_level: 3

::: benchtop_lab.checkers.p2_demonstrations
    options:
      heading_level: 3

::: benchtop_lab.checkers.p2_exam
    options:
      heading_level: 3

::: benchtop_lab.checkers.p3_first_policy
    options:
      heading_level: 3

::: benchtop_lab.checkers.p7_debugging_clinic
    options:
      heading_level: 3

::: benchtop_lab.checkers.p8_real_arm
    options:
      heading_level: 3

::: benchtop_lab.checkers.p8_dataset
    options:
      heading_level: 3

::: benchtop_lab.checkers.p8_sim_grade
    options:
      heading_level: 3

P1's checks are properties of the learner's functions, so its checker *runs* the learner's `fk()` and
`ik()` on the calibration's protocol and writes `checks.json`; it is not in `CHECKERS`, which holds only
file-reading checkers that are safe on untrusted hand-ins (ADR-061). Learners run it as
`uv run python tools/check_kinematics.py` from `projects/p1_kinematics`.

::: benchtop_lab.checkers.p1_kinematics
    options:
      heading_level: 3

## Debugging clinic

`benchtop clinic` generates project P7's cases ([Debugging clinic cases](../clinic.md)). `faults` lists the
nine faults; `assign` decides a learner's six from their seed; `record` records the scripted demonstrations;
`build` plants a case's fault; `write` writes its folder; `deploy` builds the deployment, including what
`case.json` does not say; `models` holds `case.json`'s format; `diagnosis` holds the learner's diagnosis
sheet and marks it.

::: benchtop_lab.clinic
    options:
      heading_level: 3

::: benchtop_lab.clinic.faults
    options:
      heading_level: 3

::: benchtop_lab.clinic.assign
    options:
      heading_level: 3

::: benchtop_lab.clinic.models
    options:
      heading_level: 3

::: benchtop_lab.clinic.record
    options:
      heading_level: 3

::: benchtop_lab.clinic.build
    options:
      heading_level: 3

::: benchtop_lab.clinic.write
    options:
      heading_level: 3

::: benchtop_lab.clinic.deploy
    options:
      heading_level: 3

::: benchtop_lab.clinic.diagnosis
    options:
      heading_level: 3
