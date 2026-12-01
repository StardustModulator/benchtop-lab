---
title: benchtop_core
description: API reference for the benchtop_core package.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# `benchtop_core`

::: benchtop_core
    options:
      show_root_heading: false

## Versioned documents

::: benchtop_core.schema
    options:
      heading_level: 3

## Statistics

::: benchtop_core.stats
    options:
      heading_level: 3

## Errors

::: benchtop_core.errors
    options:
      heading_level: 3

## Recording datasets

`DatasetRecorder` writes a LeRobotDataset v3 episode by episode, with a recording log, checkpoints and roll back
on resume (ADR-030). `benchtop demo` uses it; the [demonstrations guide](../../guides/demonstrations.md) shows
the command.

::: benchtop_core.compat
    options:
      heading_level: 3
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - DatasetRecorder
        - RecordingLog
