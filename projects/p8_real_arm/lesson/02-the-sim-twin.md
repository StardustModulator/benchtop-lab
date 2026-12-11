---
title: "P8 · 2. The sim twin"
description: Drive the simulated SO-101 with your real leader arm, record 50 demonstrations of the same task you will record on the bench, and write down how the twin differs from your real setup.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Chapter 2
{ .eyebrow }

# The sim twin

A **sim twin** is the simulator standing in for your follower: you move the real leader, LeRobot reads its
joints, and the simulated SO-101 copies them. Nothing can break, the cube resets itself, and because the
simulator uses the same joint names, units and 30&nbsp;fps control as the real arm, a dataset recorded this way
has the same shape as the one you will record in chapter 3. That makes it a fair yardstick: the same task,
the same hands, the same number of demonstrations, only the world changes.
{ .lead }

## Why record in simulation first

Three reasons, in order of how soon they pay off:

1. **Practice.** Recording 50 good demonstrations is a skill. In the twin a fumbled grasp costs a key press,
   not a dropped cube and a reset.
2. **A check of your calibration.** The twin starts every episode from the simulator's *folded* start pose
   (chapter 1's `folded` reference pose: base straight, upper arm back and elbow bent about 60°, above the
   table). Fold your leader the same way: if the simulated arm sits visibly off from your leader, the leader's
   calibration carries an offset that the two-arm check of chapter 1 could not see.
3. **The comparison for Distinction.** In chapter 4 you train the same recipe on this dataset and on the real
   one, and grade the twin's policy in simulation. The gap between that result and your real one is the
   subject of the `sim_vs_real` reflection.

If you only have a leader arm, this chapter is as far as the hardware path goes for you; the recording skills
carry over to P2's teleoperation and to any arm you get later.

## The twin's commands

`benchtop teleop` prints the LeRobot commands that connect your leader to the simulation. Give it your
leader's port and id, the dataset folder P8 expects and 50 episodes.

!!! question "Predict"

    The real dataset of chapter 3 will hold two 640 × 480 camera streams. Read the options of `benchtop
    teleop` (`uv run benchtop teleop --help`) and predict: which cameras will the twin record, at what image
    size, and how long can one episode last before the simulator ends it?

**Run.**

```bash
uv run benchtop teleop pick_place --leader-port /dev/ttyACM1 --leader-id my_leader \
  --out outputs/sim-twin-dataset --repo-id local/p8-sim-twin --episodes 50
```

```text
--8<-- "projects/p8_real_arm/reference/sim-twin-commands.txt"
```

**Explain.** The twin records the `front` and `wrist` cameras at 128 × 128 pixels, the size P4's policies
and its exam use, so the policy you train on it can be graded by P4's rubric in chapter 4. One episode lasts at
most `episode_length` = 1800 steps, 60&nbsp;s at 30&nbsp;fps; `--dataset.episode_time_s=120` is only a
wall-clock safety net for a computer that renders slower than real time. Write the first entry of your
**difference list** now, a note you keep for the `sim_vs_real` reflection: *the real policy will see
640 × 480 images (LeRobot's ACT does not shrink them), the twin's sees 128 × 128 renders, so "the same
recipe" is not quite the same input.*

!!! note "No wrist camera on your bench?"

    Then record the twin without one too, so both policies see the same cameras: add `--cameras front` to
    the `benchtop teleop` command above, and it prints commands that render only the front camera.

## Export the task, then drive it

The first command copies the task into a folder LeRobot can load (git ignores it; it is about 19&nbsp;MB):

```bash
uv run benchtop envs export pick_place --out envhub/pick_place
```

```text
--8<-- "projects/p8_real_arm/reference/envs-export.txt"
```

**Needs your arm** (the leader only). Run command 2, `lerobot-teleoperate`, with `uv run` in front, and move
the leader for a minute: watch how the simulated arm follows, where it lags, and how the simulated gripper
closes on the cube. Stop it with Ctrl-C. Then run command 3, `lerobot-record`, to record the 50
demonstrations. The simulation ends an episode by itself as soon as the task succeeds (or at the
60&nbsp;s limit); LeRobot's keys still apply: → ends the episode early and keeps it, ← records the episode
again, Esc stops. `--robot.env.trust_remote_code=true` lets LeRobot run the task code in the exported
folder; that code is Benchtop's own, written by `benchtop envs export`, so only use the flag on folders you
exported yourself. The [teleop
guide](../../guides/teleop.md#drive-the-simulation-with-a-leader-arm) explains every flag.

To add episodes to a recording that stopped part-way, run the same command with `--resume=true` added (and
`--dataset.num_episodes` set to the number still missing). When it is done, check it with the dataset doctor,
as you will the real one (not run while writing this lesson: it needs your recording):

```bash
uv run benchtop data check outputs/sim-twin-dataset
```

## What to watch while you record

- **Start every episode from the folded pose**, the simulator's start pose; the real follower will start
  from it too.
- **Finish cleanly.** Success in `pick_place` means the whole cube inside the box, at rest, *and let go*;
  a cube still pinched by the jaws does not count. Open the gripper and lift away.
- **Vary where you grasp from.** LeRobot resets the simulation to random cube and box positions, which is
  what you want: the policy has to learn the task, not one trajectory.
- **Add to your difference list** whatever surprises you: how the simulated cube slides, how the jaws grip,
  how quickly the arm follows.

## You keep

- `outputs/sim-twin-dataset/`: 50 demonstrations of `pick_place` recorded with your leader in the simulator.
- Your difference list, started: every way the twin differs from your bench that you have noticed so far.
