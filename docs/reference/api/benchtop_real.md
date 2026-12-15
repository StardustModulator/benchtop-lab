---
title: benchtop_real
description: API reference for the benchtop_real package.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# `benchtop_real`

::: benchtop_real
    options:
      show_root_heading: false

## Calibration check

`benchtop real calib-check` compares the leader's and the follower's calibrations ([Calibration
check](../calib-check.md)). `procedure` runs the check through an `Operator` (the terminal, a rehearsal or a
test); `poses` holds the reference poses and the capped-speed paths between them; `analysis` turns readings
into offsets and a verdict; `models` is the `calib-check.json` format; `report` writes the Markdown;
`rehearsal` simulates two arms for `--rehearse`.

::: benchtop_real.calib.procedure
    options:
      heading_level: 3

::: benchtop_real.calib.poses
    options:
      heading_level: 3

::: benchtop_real.calib.analysis
    options:
      heading_level: 3

::: benchtop_real.calib.models
    options:
      heading_level: 3

::: benchtop_real.calib.report
    options:
      heading_level: 3

::: benchtop_real.calib.rehearsal
    options:
      heading_level: 3

## Real evaluation

`benchtop real eval` logs a real evaluation on the grid mat ([Real evaluation](../real-eval.md)). `protocol`
holds the zones, the trial plan, the reset and the failure categories; `session` asks a `Recorder` (the
terminal or a test script) about each planned trial and saves after every one; `models` is the
`real-eval.json` format with its recomputed summary; `report` writes the Markdown and the `checks.json`
values; `heatmap` draws the zone heatmap; `files` saves and loads the log.

::: benchtop_real.evaluation.protocol
    options:
      heading_level: 3

::: benchtop_real.evaluation.session
    options:
      heading_level: 3

::: benchtop_real.evaluation.models
    options:
      heading_level: 3

::: benchtop_real.evaluation.report
    options:
      heading_level: 3

::: benchtop_real.evaluation.heatmap
    options:
      heading_level: 3

::: benchtop_real.evaluation.files
    options:
      heading_level: 3

## Grid mat

`benchtop real mat` writes the printable mat ([Print the grid mat](../../guides/grid-mat.md)). `geometry`
holds every dimension in base-frame millimetres; `canvas` draws the mat; `layout` places it on paper and
cuts it into sheets; `drawing` is the small vector model the sheets are drawn in; `svg` and `pdf` render it;
`aruco` holds the corner markers' bits; `files` writes them.

::: benchtop_real.mat.geometry
    options:
      heading_level: 3

::: benchtop_real.mat.canvas
    options:
      heading_level: 3

::: benchtop_real.mat.layout
    options:
      heading_level: 3

::: benchtop_real.mat.files
    options:
      heading_level: 3

::: benchtop_real.mat.drawing
    options:
      heading_level: 3

::: benchtop_real.mat.svg
    options:
      heading_level: 3

::: benchtop_real.mat.pdf
    options:
      heading_level: 3

::: benchtop_real.mat.aruco
    options:
      heading_level: 3
