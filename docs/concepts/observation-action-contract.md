---
title: The observation–action contract
description: What a Benchtop Lab policy sees and sends at every step, how the same numbers are named in the simulator, in a LeRobotDataset and on a real SO-101, and the mistakes the contract prevents.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Concepts · Primer
{ .eyebrow }

# The observation–action contract

A **contract** here is an agreement about numbers: which ones a policy receives, which ones it must send
back, in what order, units, shapes and types. Every Benchtop task, dataset and grader keeps the same one, so
a policy trained on one can be graded by another and, later, run on a real arm.
{ .lead }

## One step

Thirty times a second the policy receives an **observation** and returns an **action**:

```mermaid
sequenceDiagram
  accTitle: One control step
  accDescr: The robot sends an observation to the policy, the policy returns six joint position targets, and the robot moves for one thirtieth of a second and reports success.
  participant E as Robot (simulated or real)
  participant P as Policy
  E->>P: observation (joint positions, camera images, …)
  P->>E: action (six joint position targets)
  Note over E: moves for 1/30 s, then reports is_success
```

## The same numbers under three names

| Meaning | Simulator (`BenchtopEnv`) | LeRobotDataset | Real SO-101 follower |
| --- | --- | --- | --- |
| Six joint positions | `agent_pos`: float32, shape (6,) | `observation.state`: float32, (6,) | `shoulder_pan.pos`, …, `gripper.pos`: six floats |
| Camera image | `pixels["front"]`: uint8, (H, W, 3) | `observation.images.front`: stored as video; read as float32, (3, H, W), 0–1 | an OpenCV camera frame: uint8, (H, W, 3) |
| Objects (simulation only) | `environment_state`: float32, task-specific length | `observation.environment_state` | none: a real robot has no such sensor |
| Six joint targets | the action passed to `step` | `action`: float32, (6,) | `send_action({"shoulder_pan.pos": …, …})` |

Joint order is always `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`. Arm joints
are in degrees with zero at mid-range; the gripper runs from 0 (closed) to 100 (open). Full details are on
[SO-101 conventions](../start/conventions.md).

## What the contract rules out

- **Wrong units.** A policy that sends radians to an arm expecting degrees moves less than 2&nbsp;% of the way
  and fails silently. The units are declared once (`semantics: so101-joint-degrees-v1`) and travel with
  every feature LeRobot describes.
- **Wrong order.** Swapping two joints in an array gives a valid-looking but nonsensical action. Names travel
  with every array, so a reordering shows up as a name mismatch.
- **Relative versus absolute.** Actions are *targets*, not changes. Code that sends small changes ("+2°")
  to an arm expecting targets drives every joint towards 0°, the middle of its range.
- **Unfair inputs.** `environment_state` is the simulator telling you where the object is exactly; a real
  robot cannot. Rubrics say which inputs a graded policy may use (`policy_inputs`), and the grader refuses a
  policy that reads more.

## Where it is used

- [P0 · Meet the SO-101](../projects/p0_setup/02-meet-the-so101.md) prints every entry of an observation.
- [P0 · Look inside the dataset](../projects/p0_setup/05-look-inside-the-dataset.md) finds them in a
  dataset, and sees the image layout change.
- [Run Benchtop tasks with LeRobot](../guides/lerobot-commands.md) passes the same contract to LeRobot's own
  commands.
