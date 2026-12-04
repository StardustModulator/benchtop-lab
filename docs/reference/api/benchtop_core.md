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

## The MLP policy plugin

`benchtop_mlp` is a plain multilayer-perceptron behavior-cloning policy for LeRobot (ADR-007), P3's first
policy. LeRobot finds it with `--policy.discover_packages_path=benchtop_core.policies.mlp`; the
[training recipes](../training-recipes.md) show the commands.

::: benchtop_core.policies.mlp.configuration_mlp.BenchtopMlpConfig
    options:
      heading_level: 3
      members: [validate_features]

::: benchtop_core.policies.mlp.modeling_mlp.BenchtopMlpPolicy
    options:
      heading_level: 3
      members: [select_action, predict_action_chunk, forward, reset]

## The ACT plugin with relative actions

`benchtop_act` is LeRobot's ACT with the `use_relative_actions` switch LeRobot 0.7's ACT lacks (ADR-048): with
it on, the policy trains on offsets from the state a chunk starts from. `benchtop_mlp` has the same switch;
both build their processors with `benchtop_core.policies._relative`. LeRobot finds it with
`--policy.discover_packages_path=benchtop_core.policies.act`.

::: benchtop_core.policies.act.configuration_act.BenchtopActConfig
    options:
      heading_level: 3
      members: false

## Hardware access

`connect_so101` opens a real SO-101 follower or leader through LeRobot's motor bus, read-only unless
`allow_motion=True` (followers only); `benchtop real calib-check` uses it ([Calibration
check](../calib-check.md)). `FakeSO101Bus` is an in-memory bus for tests and rehearsals.

::: benchtop_core.compat
    options:
      heading_level: 3
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - connect_so101
        - SO101Arm
        - ArmBackend
        - MotorBus
        - MotionNotAllowedError
        - calibration_file
        - calibrate_command
        - FakeSO101Bus
