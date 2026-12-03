---
title: benchtop_sim
description: API reference for the benchtop_sim package.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# `benchtop_sim`

::: benchtop_sim
    options:
      show_root_heading: false

## Poses and rotations

::: benchtop_sim.geometry
    options:
      heading_level: 3

## Forward kinematics

::: benchtop_sim.kinematics
    options:
      heading_level: 3

## Inverse kinematics (damped least squares)

::: benchtop_sim.ik
    options:
      heading_level: 3

## Inverse kinematics with mink

::: benchtop_sim.ik_mink
    options:
      heading_level: 3

## Workspace reachability

::: benchtop_sim.reachability
    options:
      heading_level: 3

## Workspace reachability command

::: benchtop_sim.reachability_cli
    options:
      heading_level: 3

## Contact queries

::: benchtop_sim.contacts
    options:
      heading_level: 3

## Grasp and release checks

::: benchtop_sim.grasp
    options:
      heading_level: 3

## Object extent and heights

::: benchtop_sim.extent
    options:
      heading_level: 3

## Workspace regions: in-distribution and extrapolation

::: benchtop_sim.regions
    options:
      heading_level: 3

## Regions, containment and resting

::: benchtop_sim.placement
    options:
      heading_level: 3

## Hold windows and stages

::: benchtop_sim.stages
    options:
      heading_level: 3

## Perturbations

::: benchtop_sim.perturbations
    options:
      heading_level: 3
      members: false

### The `Perturbation` base class

::: benchtop_sim.perturbations.base
    options:
      heading_level: 4

### `lighting`

::: benchtop_sim.perturbations.lighting
    options:
      heading_level: 4

### `camera_pose`

::: benchtop_sim.perturbations.camera_pose
    options:
      heading_level: 4

### `textures`

::: benchtop_sim.perturbations.textures
    options:
      heading_level: 4

### `distractors`

::: benchtop_sim.perturbations.distractors
    options:
      heading_level: 4

### `object_mass`

::: benchtop_sim.perturbations.object_mass
    options:
      heading_level: 4

### `friction`

::: benchtop_sim.perturbations.friction
    options:
      heading_level: 4

### `action_noise`

::: benchtop_sim.perturbations.action_noise
    options:
      heading_level: 4

### `latency`

::: benchtop_sim.perturbations.latency
    options:
      heading_level: 4

### Registry and `family:severity` specs

::: benchtop_sim.perturbations.registry
    options:
      heading_level: 4

### Procedural textures

::: benchtop_sim.perturbations.procedural
    options:
      heading_level: 4

## Routes around a wall

::: benchtop_sim.route
    options:
      heading_level: 3

## Tasks: `push`, `pick_lift`, `pick_place`, `sort`, `stack` and `obstacle_place`

Each task's full card, generated from the same code, is under [Tasks](../tasks/index.md).

::: benchtop_sim.tasks.push
    options:
      heading_level: 3

::: benchtop_sim.tasks.pick_lift
    options:
      heading_level: 3

::: benchtop_sim.tasks.pick_place
    options:
      heading_level: 3

::: benchtop_sim.tasks.sort
    options:
      heading_level: 3

::: benchtop_sim.tasks.stack
    options:
      heading_level: 3

::: benchtop_sim.tasks.obstacle_place
    options:
      heading_level: 3

## Scripted experts

`make_expert` builds the expert for any task ([ADR-029](../../DECISIONS.md#adr-029-scripted-experts-read-the-policy-observation-and-track-cartesian-waypoints)). It reads `agent_pos` and `environment_state` — the observation a state-based policy receives — and returns joint targets in LeRobot units at 30&nbsp;fps. The `sort` expert also reads the episode’s instruction, the same text a language policy receives, to learn which cube to move. The arm chain comes from the environment’s model, including the mount. A free-space move is a minimum-jerk in joint space between two solved poses. A push follows a straight line one step at a time, so the cube stays against the fingers. The four carrying experts share one script, `CarryExpert`: grasp, lift, carry, lower, release and retreat, timed in seconds. The `obstacle_place` expert goes around one end of the wall on the way; which end is a fair coin drawn from the episode seed, never from the scene, so a dataset holds both routes in equal numbers ([ADR-037](../../DECISIONS.md#adr-037-the-obstacle_place-expert-draws-its-route-from-the-episode-seed-and-envs-expert-report)).

::: benchtop_sim.experts
    options:
      heading_level: 3
      members:
        - make_expert
        - FSMExpert
        - PlaybackExpert
        - ReachExpert
        - PushExpert
        - PickLiftExpert
        - CarryExpert
        - CarryPlan
        - CarryTiming
        - onto
        - PickPlaceExpert
        - SortExpert
        - StackExpert
        - ObstaclePlaceExpert
        - DetourTiming
        - draw_route
        - EXPERT_TASKS
        - named_colour
        - CartesianPlanner
        - Trajectory
        - ExpertError
        - PlanError
        - ObservedObject
        - read_agent
        - read_objects
        - OPEN
        - CLOSED
        - tool_down_rotation
        - jaw_heading
        - clear_heading
        - NEAR_OBSTACLE_M
        - yaw_of

## Oracles for task tests

::: benchtop_sim.oracles
    options:
      heading_level: 3

::: benchtop_sim.carry_oracles
    options:
      heading_level: 3

## Task cards for the docs site

::: benchtop_sim.taskdocs
    options:
      heading_level: 3

## Constructed states for tests

::: benchtop_sim.constructed
    options:
      heading_level: 3

## EnvHub export

`benchtop_sim.envhub` writes a task as a self-contained LeRobot EnvHub folder; the
[LeRobot commands guide](../../guides/lerobot-commands.md) shows how to use one.

::: benchtop_sim.envhub
    options:
      heading_level: 3
      members:
        - export
        - export_all
        - verify
        - ExportResult
        - requirement_pins
        - hub_env_source

## Demonstrations

`benchtop_sim.demo` runs a scripted expert (or any controller) for one episode and hands LeRobot-shaped frames
to a sink, without importing LeRobot. The [demonstrations guide](../../guides/demonstrations.md) shows the
`benchtop demo` command built on it.

::: benchtop_sim.demo
    options:
      heading_level: 3

## Teleoperation

`benchtop_sim.teleop` drives the gripper in Cartesian space through Benchtop’s own inverse kinematics, because
LeRobot 0.7’s `keyboard` teleoperator emits key presses and `keyboard_ee` end-effector deltas, neither of which
a joint-space SO-101 simulation takes. Keys and gamepad sticks move a target pose (tip position, approach
pitch, wrist roll); `CartesianTeleop` follows it at a bounded speed with `JogSolver`, a warm-started solve
that puts the tip first and the pitch second, and returns joint targets in LeRobot units. It has the
`reset`/`act` interface of a scripted expert, so a teleoperated episode records exactly like a demonstration
([ADR-038](../../DECISIONS.md#adr-038-teleoperation-a-cartesian-controller-in-benchtop_sim-terminal-keys-in-benchtop_lab-leader-arms-through-lerobot)).
The [teleoperation guide](../../guides/teleop.md) shows the `benchtop teleop` command built on it.

::: benchtop_sim.teleop
    options:
      heading_level: 3
      members: false

::: benchtop_sim.teleop.keys
    options:
      heading_level: 3

::: benchtop_sim.teleop.jog
    options:
      heading_level: 3

::: benchtop_sim.teleop.controller
    options:
      heading_level: 3

::: benchtop_sim.teleop.gamepad
    options:
      heading_level: 3

::: benchtop_sim.teleop.script
    options:
      heading_level: 3
