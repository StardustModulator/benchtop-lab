---
title: "P0 · 3. How LeRobot sees a robot"
description: LeRobot's four building blocks (robot, teleoperator, dataset, policy), how a simulated SO-101 stands in for the real follower arm, and how to export a Benchtop task for LeRobot's own commands.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 3 of 7
{ .eyebrow }

# How LeRobot sees a robot

LeRobot does not care whether an arm is made of motors or of equations. It talks to anything that observes
and accepts actions in the agreed form. This chapter names the four pieces it is built from and makes the
simulated SO-101 one of them.
{ .lead }

## Four building blocks

```mermaid
flowchart TB
  accTitle: LeRobot's four building blocks
  accDescr: A teleoperator or a policy sends actions to the robot; the robot sends observations to the policy and, with the actions, 30 times a second to a dataset; the dataset trains the policy.
  T["Teleoperator<br/>leader arm, keyboard,<br/>key script"] -- actions --> R["Robot<br/>SO-101 follower,<br/>real or simulated"]
  P["Policy<br/>a trained network"] -- actions --> R
  R -- observations --> P
  R -- "observations + actions,<br/>30 per second" --> D[("Dataset<br/>LeRobotDataset v3")]
  D -- training --> P
```

- A **robot** is something LeRobot can read observations from and send actions to. The SO-101 *follower*
  is the arm that does the work; LeRobot labels its datasets with the robot type `so_follower` (on the
  command line, a real arm is `--robot.type=so101_follower`).
- A **teleoperator** produces actions while a person is in control: a second SO-101 used as a *leader arm*
  that you move by hand, a gamepad, or a keyboard mapping.
- A **dataset** is a recording of what the robot observed and the actions it was sent, frame by frame, with
  the camera images stored as video. LeRobot's format is the **LeRobotDataset v3**.
- A **policy** maps observations to actions. You will train your first one in P3; it learns from a dataset
  and then takes the teleoperator's place.

Recording a dataset is "teleoperator drives robot, everything is written down". Evaluating a policy is "policy
drives robot, count the successes". The robot in the middle can be real or simulated.

## A simulated robot that looks real

LeRobot has a robot type called `sim` that wraps a simulated environment behind the same interface as a real
arm. Given a Benchtop task, it reports the same six joint names, takes the same six targets in the same units,
and declares the same robot type, `so_follower`, so a dataset recorded in simulation is labelled the way a
real SO-101 dataset is.

That agreement is written down once, as the **conventions** every Benchtop task declares to LeRobot:

```bash
uv run python -c "from benchtop_sim.so101 import LEROBOT_SIM; print(LEROBOT_SIM)"
```

<!-- benchtop:output reference/lerobot_sim.txt -->
```text
{'fps': 30, 'control_mode': 'position', 'semantics': 'so101-joint-degrees-v1', 'state_names': ('shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', 'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos'), 'action_names': ('shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', 'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos'), 'robot_type': 'so_follower'}
```

`control_mode: position` says actions are joint position targets; `semantics` names the units (joint
degrees, gripper 0–100). LeRobot reads these declarations when it loads a task and checks the frame rate
and control mode; it also stores `semantics` with every feature it describes, so two environments whose
numbers mean different things (degrees in one, radians in the other) never compare as the same.

What does *not* carry over is everything physical: the simulated motors have no backlash or overheating, the
lighting never changes unless a task changes it on purpose, and the cameras never slip in their mounts. Later
projects add those differences back as *perturbations*, and P8 measures them on a real arm.

## Export a task for LeRobot

LeRobot loads simulated environments through **EnvHub**: a folder (or a Hugging Face repository) holding an
`env.py` that builds the environment. Export `reach` into your outputs:

```bash
uv run python -c "from benchtop_sim.envhub import export; export('reach', './outputs/envhub/reach')"
ls outputs/envhub/reach
du -sh outputs/envhub/reach
```

<!-- benchtop:output reference/export-ls.txt -->
```text
LICENSE  NOTICE  README.md  _vendor  benchtop_export.json  env.py  requirements.txt
19M	outputs/envhub/reach
```

The folder is self-contained (about 19&nbsp;MB, mostly the arm's 3D meshes in `_vendor/`): it carries its own copy
of the simulator, so LeRobot can load it without Benchtop Lab installed. `README.md` is the task card;
`benchtop_export.json` lists a checksum for every file.

!!! warning "Start local paths with `./`"

    LeRobot reads a path that is not an existing folder as a Hugging Face repository id. Written as
    `./outputs/envhub/reach`, a typo stops with an error instead of downloading somebody else's code. The
    [LeRobot commands guide](../../guides/lerobot-commands.md) explains the flags you will pass with it.

**Answer now:** quiz question 5. Next: [Record five demonstrations](04-record-five-demonstrations.md).
