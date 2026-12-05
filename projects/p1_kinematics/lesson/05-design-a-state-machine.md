---
title: "P1 · 5. Design a state-machine expert"
description: What a pick_lift expert observes, how to point the gripper straight down with the jaws across the cube, and how to build a finite-state machine whose transitions check what actually happened instead of trusting a timer.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 5 of 7
{ .eyebrow }

# Design a state-machine expert

An **expert** is a policy you write by hand: rules instead of a trained network. Benchtop Lab uses experts to
record demonstrations (P2) and as a yardstick for learned policies (P3 on). In this chapter you design one
for `pick_lift`: grasp a 3&nbsp;cm cube, lift it at least 5&nbsp;cm and hold it there for 1&nbsp;second.
{ .lead }

## What the expert sees and sends

A P1 expert gets the same observation a state-based policy gets (the rubric's `policy_inputs` are `state`
and `environment_state`), once per control step, 30 times a second:

- `agent_pos`: the six joint positions, degrees for the arm and 0–100 for the gripper;
- `environment_state`: the cube's pose, its centre (*x*, *y*, *z*) in metres in the base frame and its
  orientation as a quaternion (*w*, *x*, *y*, *z*).

It returns an **action**: six absolute joint targets in the same units. The simulated servos then move
towards those targets; they do not teleport there. An episode lasts at most 300 steps (10&nbsp;s).

!!! question "Predict"

    The cube is turned by a random angle about the vertical. Which numbers of `environment_state` carry that
    angle? And before the robot has done anything, which stage will the task report?

**Run.**

```bash
uv run python lesson/code/observe.py
```

``` { .python title="lesson/code/observe.py" }
--8<-- "projects/p1_kinematics/lesson/code/observe.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/observe.txt"
```

**Explain.**

- The cube's centre is 15&nbsp;mm above the table (half of 30&nbsp;mm), 249&nbsp;mm forward and 57&nbsp;mm to
  the right.
- Its turn is in the quaternion: only *w* and *z* are non-zero, so it is a pure rotation about the vertical,
  by $2 \operatorname{atan2}(0.643, 0.766) \approx 80°$. A cube looks the same every 90°, so what matters to
  the gripper is that angle modulo 90°.
- The stage is empty: nothing has happened yet. It becomes `reach` when the TCP comes within 3&nbsp;cm of the
  cube, then `grasp`, `lift` and `hold` (success). The task's `info` reports it at every step; your expert
  may read it while you debug, but the grader gives the expert no privileged information, so make decisions
  from the observation.
- `agent_pos` starts near home, with a small random offset per seed (P0, chapter&nbsp;2).

## The grasp, in numbers

A reliable grasp of a small cube from above needs three things:

1. **The gripper pointing straight down.** The TCP frame's *x* axis points out between the fingertips (the
   **approach axis**); it must point along −*z*.
2. **The jaws across a pair of faces.** The TCP frame's *z* axis is the **jaw axis**, the direction the
   fingers close along. It must lie along a face normal of the cube: the cube's yaw, plus a multiple of 90°.
   Choose the multiple that keeps the wrist comfortable, for example the face normal closest to the
   direction from the base to the cube.
3. **The right height.** Benchtop Lab's built-in expert pinches with the TCP 8&nbsp;mm above the table, a
   little below the cube's centre, so the fingertips grip the lower half of the cube.

A position-only `ik()` cannot guarantee 1 and 2: five joints place the TCP but leave its orientation to
chance. So extend your solver with an optional **rotation target**, `ik(target_m, start_deg,
rotation=R_target)`, where `R_target` is the 3 × 3 matrix whose columns are the wanted *x*, *y* and *z* axes
of the TCP frame. Stack a rotation error under the position error in the same damped least-squares step:

- the rotation error is $e_R = \tfrac{1}{2} \sum_{i} r_i \times r_i^\ast$, where $r_i$ and $r_i^\ast$ are the
  current and wanted columns (it is zero when they agree, and points along the axis to turn about);
- its Jacobian rows have, for each joint, the world direction of that joint's axis: the *z* column of the
  joint's frame, which your `fk()` product already computes;
- weight the rotation rows so that position and orientation count comparably: Benchtop Lab's own solver
  counts one radian of orientation error like 0.1&nbsp;m of position error.

Five joints cannot satisfy six independent conditions in general, but a top-down grasp is a special case the
SO-101 can always reach inside its workspace: the shoulder, elbow and wrist-flex joints share parallel axes,
so pointing down costs one condition, not three, and `wrist_roll` turns the jaws about the vertical. The
[Jacobians and inverse kinematics](../../concepts/jacobians-and-ik.md) primer derives the rotation error.

## A state machine

A **finite-state machine** (FSM) is a small set of named **states**, each with its own action, and
**transitions** between them that fire when a condition holds. It is the simplest way to write sequential
behaviour that stays readable: at every step the expert knows which state it is in, does that state's thing,
and checks whether to move on.

```mermaid
stateDiagram-v2
  accTitle: A pick_lift state machine with a retry
  accDescr: Approach moves above the cube with the gripper open. When the joints have arrived, Descend lowers the gripper to the grasp height. When it has arrived, Close shuts the gripper. If the gripper reading settles well above zero, the cube is held and Lift raises it; then Hold keeps it still until the episode ends. If the gripper closes almost to zero, the grasp missed, and the expert opens the gripper and returns to Approach, reading the cube's pose again. Any state that takes too long also returns to Approach.
  [*] --> Approach
  Approach --> Descend: joints arrived above the cube
  Descend --> Close: joints arrived at grasp height
  Close --> Lift: gripper reading settled above ~5
  Close --> Approach: gripper closed on air (reading near 0)
  Lift --> Hold: joints arrived 7 cm up
  Approach --> Approach: timeout, re-plan
  Hold --> [*]
```

Two rules make a state machine robust:

- **Transition on what you observe, not on a timer alone.** "The joints have arrived" means every arm joint
  of `agent_pos` is within about a degree of the state's target. A timer is still useful as a **timeout**,
  so a stuck state cannot wait forever.
- **Move in small steps.** Interpolate each state's joint targets over many control steps instead of sending
  the final target at once. A target 60° away makes the servo slam across, and the arm knocks the cube
  away. The built-in expert moves between poses in 1–1.5&nbsp;s (30 to 45 steps) with a **minimum-jerk**
  profile, which starts and stops gently; linear interpolation is a fine first version.

### How do you know the grasp worked?

The observation has no "grasped" flag. But it has the gripper's measured position, and a jaw that closes on
a cube stops at the cube.

!!! question "Predict"

    Command the gripper fully closed (0) twice: once on empty air, once with the cube between the jaws.
    What will `agent_pos[5]` read each time?

**Run.**

```bash
uv run python lesson/code/gripper_reading.py
```

``` { .python title="lesson/code/gripper_reading.py" }
--8<-- "projects/p1_kinematics/lesson/code/gripper_reading.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/gripper_reading.txt"
```

**Explain.** On air the gripper reaches what it was told, 0. On the cube it stalls at 17.4, because the
cube is in the way: the servo keeps pushing (that push is the grip force) but cannot get further. That gap
is your grasp sensor: after closing, a reading that settles near 0 means the jaws missed, so open and try
again; a reading well above 0 means you are holding something. The same check works on the real SO-101,
whose servos report their position the same way. (Notice the command: the built-in expert also sends 0
while holding, and lets the stalled servo do the squeezing.)

## Your turn: `PickLiftFSM`

In `starter/p1/expert.py`, complete the class `PickLiftFSM`. The grader creates it with no arguments, then
calls:

- `bind(env)` once, before the first episode: build what you need from `env.model` (your kinematics read
  the arm from the model file, so you may not need it at all);
- `reset(obs, info)` at the start of every episode: forget **everything** from the previous episode. One
  object plays all the episodes a grading worker runs, so leftover state makes results depend on the order
  of the seeds;
- `act(obs, info)` once per step: return the six joint targets, a NumPy array, in LeRobot units.

Start with the five states and no retry. Get it to pick up the cube for seed 0, then for ten seeds in a
row, before you add the retry and the timeouts. Chapter&nbsp;6 grades it.
