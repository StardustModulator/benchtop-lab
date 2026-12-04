---
title: Reference
description: Command-line, Python API and file-format reference for Benchtop Lab.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Reference

Exact descriptions of commands, Python interfaces and file formats. The reference is generated from the code
where possible, so it cannot drift from what is installed.
{ .lead }

| Reference | Source | State |
| --- | --- | --- |
| [Command line](cli.md) | The `benchtop` command | Available |
| [Python API](api/index.md) | Docstrings of the six packages | Available, grows with the code |
| [File formats](schemas/index.md) | `rubric.yaml`, `results.json` and the doctor report, with their JSON Schemas | Available |
| [Tasks](tasks/index.md) | One card per task, generated from its code | `reach`, `push`, `pick_lift`, `pick_place`, `sort`; grows to seven |
| [Dataset doctor checks](dataset-doctor.md) | What each check finds, its severity, and the score | D1–D5; grows to D17 |
| [Reference datasets](reference-datasets.md) | Scripted-expert demonstrations of every task, their cards and doctor reports | Seven tasks, built locally |
| [Debugging clinic cases](clinic.md) | `benchtop clinic`: the nine faults, case folders and their deployment | Nine faults; P7's lesson follows |
| [Training recipes](training-recipes.md) | The CPU recipes for P3's MLP-BC and ACT-state policies, with measured training times | Two recipes, measured |
| [Calibration check](calib-check.md) | `benchtop real calib-check`: leader and follower offsets, joint by joint | Relative check; an absolute check against the mat's touch points T1, T2 is a follow-up (ADR-049) |
| [Real evaluation](real-eval.md) | `benchtop real eval`: the grid-mat protocol, the trial log, the zone heatmap and the report-card checks | Available; print the mat with [`benchtop real mat`](../guides/grid-mat.md) |
