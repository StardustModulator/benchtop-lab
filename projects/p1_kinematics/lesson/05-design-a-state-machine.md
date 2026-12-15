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

A P1 expert gets the same observation a state-based policy gets (the rubric's `policy_inputs` are `state`,
which is `obs["agent_pos"]`, and `environment_state`), once per control step, 30 times a second:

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
  cube or a jaw touches it, then `grasp` (both jaws pinch the cube and it is off the table), `lift` (the
  cube is held at least 5&nbsp;cm up) and `hold` (success: held up for 1&nbsp;s).
- `agent_pos` starts near home, with a small random offset per seed
  ([P0, chapter&nbsp;2](../p0_setup/02-meet-the-so101.md)).

!!! warning "Decide from the observation only"

    The grader passes your expert the task's full `info` (the `stage`, contact-based `metrics` such as
    `lift_m`) and `bind(env)` hands it the simulator itself. A real robot has none of that: no simulator
    tells it whether the cube is grasped. P1 runs on the honour system, like every hand-in here: your
    expert's decisions may use only `obs["agent_pos"]` and `obs["environment_state"]`, and your own `fk()`,
    `jacobian()` and `ik()`, not Benchtop Lab's `benchtop_sim.kinematics`, `benchtop_sim.ik` or
    `benchtop_sim.experts`. Printing `info["stage"]` while you debug is fine.

## The grasp, in numbers

The grasp is planned in the **TCP frame**, the `gripperframe` site's own axes, so first find out which way
they point.

!!! question "Predict"

    The arm's home pose tilts the gripper forward and down. Which of the TCP frame's axes will point roughly
    forward and down: the one out between the fingertips, or the one from jaw to jaw?

**Run.** This program prints the TCP frame's three axes, written in the base frame, at the home pose:

```bash
uv run python lesson/code/tcp_axes.py
```

``` { .python title="lesson/code/tcp_axes.py" }
--8<-- "projects/p1_kinematics/lesson/code/tcp_axes.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/tcp_axes.txt"
```

**Explain.** The TCP's *x* axis points forward and down, along the fingers: it is the **approach axis**,
pointing out between the fingertips. Its *z* axis is the **jaw axis**, the direction the fingers close along;
at home it points up and forward, at right angles to the fingers. Its *y* axis completes the frame (here,
almost exactly the base's left).

A reliable grasp of a small cube from above then needs three things:

1. **The gripper pointing straight down:** the approach axis along −*z*.
2. **The jaws across a pair of faces:** the jaw axis along a face normal of the cube, which is the cube's
   yaw plus a multiple of 90°. Choose the multiple that keeps the wrist comfortable; the built-in expert takes
   the face normal closest to the direction from the base to the cube.
3. **The right height.** The built-in expert pinches with the TCP 8&nbsp;mm above the table, a little below
   the cube's centre, so the fingertips grip the lower half of the cube.

In P1's suites the cube always starts in a band in front of the arm, 17–26&nbsp;cm from the base and at most 35° to
either side, chosen so that a grasp from straight above is within reach.

A position-only `ik()` cannot guarantee 1 and 2: five joints place the TCP but leave its orientation to
chance. So extend your solver with an optional **rotation target**, `ik(target_m, start_deg,
rotation=R_target)`, where `R_target` is the 3&nbsp;×&nbsp;3 matrix whose columns are the wanted *x*, *y* and
*z* axes of the TCP frame. For a jaw axis at heading $\psi$ (radians from +*x* in the table plane) those
columns are $x^\ast = (0, 0, -1)$, $z^\ast = (\cos\psi, \sin\psi, 0)$ and $y^\ast = z^\ast \times x^\ast$.

First, a small refactor: the rotation rows need each joint's frame and the TCP's rotation, not only the TCP
position. Split `fk()` into a helper, `frames(q_deg)`, that returns `(tcp, joints)`: the whole
4&nbsp;×&nbsp;4 TCP transform and the list of every joint's frame along the way. Keep `fk()` as the position
part of it, `frames(q_deg)[0][:3, 3]` (TODO&nbsp;4). Then stack a rotation error under the position error in
the same damped least-squares step (TODO&nbsp;5):

- the rotation error is $e_R = \tfrac{1}{2} \sum_{i} r_i \times r_i^\ast$, where $r_i$ and $r_i^\ast$ are the
  current and wanted columns (it is zero when they agree, and points along the axis to turn about; it is
  also zero, wrongly, for a half-turn error, which is one more reason to start from all zeros below);
- the rotation Jacobian $J_R$ has, in column $j$, the world direction of joint $j$'s axis: the *z* column of
  that joint's frame from the helper;
- weight the rotation rows with $w = 0.1$&nbsp;m per radian, so a radian of orientation error counts like
  10&nbsp;cm of position error (Benchtop Lab's own solver uses this value), and take the usual damped step on
  the stacked error and Jacobian:

$$
e = \begin{bmatrix} p^\ast - p \\ w\, e_R \end{bmatrix},
\qquad
J = \begin{bmatrix} J_p \\ w\, J_R \end{bmatrix},
\qquad
\Delta\theta = J^\top \left( J J^\top + \lambda^2 I \right)^{-1} e .
$$

Two things change around the step. **Stop** only when both errors are small: the position within
`TOLERANCE_M` and the angle between the two frames, $\arccos\big((\operatorname{tr}(R^\top R^\ast) - 1)/2\big)$,
within `ROTATION_TOLERANCE_RAD` (10<sup>-3</sup>&nbsp;rad in the starter). And **compare attempts** with one
number that counts both, the same way the step does: position error plus $w$ times that angle. The attempt
with the smallest such cost is the one `ik()` returns when none converges.

Five joints cannot meet six conditions in general. A top-down grasp asks fewer than it seems: the shoulder,
elbow and wrist-flex joints turn about parallel axes, so pointing the approach axis down is one condition,
not two, and `wrist_roll` turns the jaws about the vertical. Inside the cube's band the SO-101 can meet them
all, almost exactly. Near its edges a straight-down wrist stops short: Benchtop Lab's own expert accepts a
solve whose TCP is within 2&nbsp;cm and whose orientation is within 20° of the request, and keeps the best
attempt. Two more lessons from the built-in expert:

- **Solve the grasp from the middle of the joint limits** (all zeros), not from the current pose: from the
  current pose the solver can land on a solution with the wrist flipped over, and the arm then twists its
  wrist on the way down.
- **Solve the pre-grasp and the lift from the grasp solution**, so the three poses lie on one branch and the
  descent is a short, straight move.

The [Jacobians and inverse kinematics](../../concepts/jacobians-and-ik.md) primer derives the rotation
error.

## A state machine

A **finite-state machine** (FSM) is a small set of named **states**, each with its own action, and
**transitions** between them that fire when a condition holds. It is the simplest way to write sequential
behaviour that stays readable: at every step the expert knows which state it is in, does that state's thing,
and checks whether to move on.

```mermaid
stateDiagram-v2
  accTitle: A pick_lift state machine with a retry
  accDescr: Approach moves above the cube with the gripper open. When the joints have arrived, Descend lowers the gripper to the grasp height. When it has arrived, Close shuts the gripper. If the gripper reading settles well above zero, the cube is held and Lift raises it; then Hold keeps it still until the episode ends. If the gripper closes almost to zero, the grasp missed, and the expert opens the gripper and returns to Approach, reading the cube's pose again. A descent that takes too long also returns to Approach; Approach itself re-plans from the latest cube pose.
  [*] --> Approach
  Approach --> Descend: joints arrived above the cube
  Descend --> Close: joints arrived at grasp height
  Close --> Lift: gripper reading settled above ~5
  Close --> Approach: gripper closed on air (reading near 0)
  Lift --> Hold: joints arrived 7 cm up
  Descend --> Approach: timeout
  Hold --> [*]
```

The same machine as a table. Every arm target is an IK pose with the top-down grasp rotation. The targets
are the built-in expert's, a tested starting point; the "leave when" conditions are yours to design, and the
thresholds in them are suggestions.

| State | Arm target | Gripper | Leave when |
| --- | --- | ---: | --- |
| Approach | 6&nbsp;cm above the grasp point | 50 | every arm joint within about 1° of its target → Descend |
| Descend | the grasp point: the cube's *x* and *y*, the TCP 8&nbsp;mm above the table | 50 | arrived → Close; too long → Approach |
| Close | unchanged | 0 | reading settled: above about 5 → Lift; near 0 → open, then Approach |
| Lift | 7&nbsp;cm above the grasp point | 0 | arrived → Hold |
| Hold | unchanged | 0 | never: the episode ends after 1&nbsp;s held |

"Settled" can mean "changed by less than about 0.5 a step for a few steps". For timing, the built-in expert
moves to the pre-grasp in 45 steps and settles for 5, descends in 30 and waits 8, closes in 15 and squeezes
for 10, and lifts in 45. The constants at the top of `starter/p1/expert.py` are suggestions from the
reference solution, not requirements: its `WAIT_STEPS` are timeouts (how long a state may wait for its
arrival before giving up), `AT_CUBE_M` lets Descend arrive when your `fk()` puts the TCP within 4&nbsp;mm of
the grasp point instead of by joint angles, and `MOVE_STEPS["reopen"]` with `MAX_ATTEMPTS` sizes the
table's "open, then Approach" retry.

Two rules make a state machine robust:

- **Transition on what you observe, not on a timer alone.** "The joints have arrived" means every arm joint
  of `agent_pos` is within about a degree of the state's target. A timer is still useful as a **timeout**,
  so a stuck state cannot wait forever.
- **Move in small steps.** Interpolate each state's joint targets over many control steps instead of sending
  the final target at once. A target 60° away makes the servo slam across, and the arm knocks the cube
  away. The built-in expert moves between poses in 1–1.5&nbsp;s (30 to 45 steps) with a **minimum-jerk**
  profile, which starts and stops gently; linear interpolation is a fine first version.

### The gripper's 0–100 scale

The gripper is a sixth joint, the moving jaw's hinge, with a range of −10° to 100° in the model. LeRobot maps
that range linearly onto 0 (closed, −10°) to 100 (open, 100°), so one unit is 1.1° of jaw angle. Benchtop
Lab's built-in expert approaches with 50, half open, which leaves the jaws comfortably wider than the cube.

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

**Explain.** On air the gripper reaches what it was told, 0. On the cube it stalls at 17.4 (a jaw angle of
about 9°), because the cube is in the way: the servo keeps pushing (that push is the grip force) but
cannot get further. That gap is your grasp sensor: after closing, a reading that settles near 0 means the jaws missed, so open and try
again; a reading well above 0 means you are holding something. The same check works on the real SO-101,
whose servos report their position the same way. (Notice the command: the built-in expert also sends 0
while holding, and lets the stalled servo do the squeezing. The program reads the gripper once the task
reports `lift`, when the cube is already held 5&nbsp;cm up: 51&nbsp;mm in this run.)

## Your turn: `PickLiftFSM`

In `starter/p1/expert.py`, complete the class `PickLiftFSM`. The grader creates it with no arguments, then
calls:

- `bind(env)` once per grading worker, before its first episode: build what you need from `env.model` (your
  kinematics read the arm from the model file, so you may not need it at all);
- `reset(obs, info)` at the start of every episode: forget **everything** from the previous episode. One
  object plays all the episodes a grading worker runs, so leftover state makes results depend on the order
  of the seeds;
- `act(obs, info)` once per step: return the six joint targets, a NumPy array, in LeRobot units.

Start with the five states and no retry. Get it to pick up the cube for one seed, then for ten in a row
(`PYTHONPATH=starter uv run benchtop grade practice.yaml -p p1.expert:PickLiftFSM --suites nominal
--episodes 10 --no-videos --out outputs/practice`), before you add the retry and the timeouts.
`uv run pytest starter/tests/test_expert.py -q` checks the grader's contract (six finite targets, a
`reset` that forgets) and plays three validation seeds.

**Iterate on practice seeds, not on the exam.** `practice.yaml` in the project folder runs your expert on
30 **validation** seeds per suite (the `val` split, kept for you to experiment with; a **seed** fixes the
cube's start and the arm's offset for one episode, and a **suite** is a batch of episodes under one
condition, as chapter&nbsp;6 explains), nominal and under
action noise and latency at three severities, and films every failure:

```bash
PYTHONPATH=starter uv run benchtop grade practice.yaml -p p1.expert:PickLiftFSM --out outputs/practice
```

Open `outputs/practice/report.html` to watch the failures; add `--no-videos` when you only want the numbers.
The run ends with a grade line: its one criterion is the nominal rate an exam Pass needs (a rate of at least 0.92: 28 of 30),
so "Pass" there is a practice target, not your P1 grade. Benchtop Lab's built-in expert scores 30, 29, 24, 11
and 30, 30, 30 of 30 on these suites (nominal, noise 1–3, latency 1–3).
Grade on the exam seeds (chapter&nbsp;6) once you are happy, so the exam stays a test your expert has never
been tuned on.
