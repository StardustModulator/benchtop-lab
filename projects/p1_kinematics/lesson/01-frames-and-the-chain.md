---
title: "P1 · 1. Frames and the kinematic chain"
description: Coordinate frames, the SO-101's chain of bodies and joints as its MJCF model describes it, the tool-centre point, and the base frame every position in Benchtop Lab is measured in.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 1 of 7
{ .eyebrow }

# Frames and the kinematic chain

A robot arm is a chain of rigid parts joined by motors. To say where its gripper is, you need a way to say
where each part is relative to the one before it. This chapter gives you that vocabulary and reads the
SO-101's chain straight out of its model file.
{ .lead }

## Frames

A **frame** is a point (its *origin*) plus three perpendicular directions called *x*, *y* and *z*. Every
position is measured in some frame. Benchtop Lab measures positions in the arm's **base frame**, fixed to the
table under the arm:

- *x* points forward, away from the arm, towards the workspace;
- *y* points to the arm's left;
- *z* points up.

Units are **metres** in code and millimetres (mm) in most of the text, because the numbers that matter here
are millimetres: the cube is 30&nbsp;mm wide and P1's forward kinematics must be right to within 1&nbsp;mm.

Each rigid part of the arm carries its own frame, which moves with it. Saying "the elbow sits at
(−112.6, −28.0, 0)&nbsp;mm" only means something once you say *in whose frame*: here, the upper arm's. The
[Frames and transforms](../../concepts/frames-and-transforms.md) primer has the maths; this chapter needs
only the idea.

## The chain in the model file

The simulated SO-101 is described by an **MJCF** file, MuJoCo's XML format: `so101.xml`, vendored from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). It nests **bodies** (rigid parts)
inside each other. Each body has:

- a fixed **offset** from its parent: a position `pos` and a rotation `quat`, a *quaternion* (four numbers,
  `w x y z`, that encode a rotation);
- at most one **joint**, here always a *hinge* that turns the body about one **axis**;
- optional **sites**: named frames that do nothing physically but mark a point of interest.

The point of interest for P1 is the site `gripperframe`, the **tool-centre point** (TCP): the spot between
the jaw tips where a cube sits when it is grasped. "Where is the gripper?" always means "where is the TCP?".

!!! question "Predict"

    The arm has five motors before the gripper. How many bodies do you expect after the base, up to and
    including the gripper, and do you expect the joints to turn about different axes (some about *x*, some about *y*)?

**Run.** From the project folder:

```bash
uv run python lesson/code/read_chain.py
```

``` { .python title="lesson/code/read_chain.py" }
--8<-- "projects/p1_kinematics/lesson/code/read_chain.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/read_chain.txt"
```

**Explain.**

- Five bodies, one per arm joint, each nested in the one above: base → shoulder → upper arm → lower arm →
  wrist → gripper. The `base` body sits at the world origin with no rotation, so the base frame and the
  model's world frame are the same, and the chain starts at `shoulder`. The gripper's own jaw joint moves
  only the moving jaw, not the TCP, so forward kinematics needs the five arm joints only.
- Every joint turns about the *z* axis **of its own body's frame**. The model makes them different in the
  world by rotating each body's frame (its `quat`) so that its *z* axis points the way the motor turns. Your
  code can therefore treat every joint the same way: a rotation about local *z*.
- Every offset is non-zero in at least two directions. The arm is not a neat planar stick figure; that is
  why you read the offsets from the model instead of measuring them with a ruler.
- The TCP is 98.1&nbsp;mm along the gripper body's −*z* axis and 12.0&nbsp;mm along its *x* axis: 98.9&nbsp;mm from
  the body's origin in all. Forget that offset and your
  forward kinematics is off by about 10&nbsp;cm: chapter&nbsp;2 measures it.
- The ranges are the joint limits in degrees. Zero is the middle of each motor's range (LeRobot's
  "new calibration", [P0 chapter 2](../p0_setup/02-meet-the-so101.md)); `wrist_roll` is slightly off-centre.

Put together, the chain looks like this at the home pose the tasks start from:

<figure markdown class="scroll-figure">
  ![Side view of the SO-101 at its home pose, drawn from the model file with x forward to the right and z up. The chain climbs from the base on the table through shoulder_pan, shoulder_lift, elbow_flex (folded back above the shoulder), wrist_flex and wrist_roll to the TCP, which sits about 26 cm forward and 12 cm above the table. shoulder_lift, elbow_flex and wrist_flex turn about parallel axes pointing into the page; shoulder_pan turns about the vertical and wrist_roll about the gripper.](figures/chain-side-view.svg){ width="720" }
  <figcaption>The SO-101's chain at the home pose (0, −60, 60, 35, 0 degrees), seen from the arm's right,
  drawn with MuJoCo's forward kinematics from the model file
  (<code>tools/make_figures.py</code>). A crossed circle is a joint whose axis points into the page: the
  three middle joints turn about parallel axes, so they move the gripper within one vertical plane, which
  <code>shoulder_pan</code> swings around. Offsets across the page (along <em>y</em>, under
  2&nbsp;cm) are flattened.</figcaption>
</figure>

## Degrees and radians

MuJoCo, NumPy's `sin` and `cos`, and every formula in this project work in **radians**: a full turn is
2π&nbsp;radians, so 1&nbsp;radian is about 57.3°. LeRobot, the dataset files and the real robot work in
**degrees**. Convert exactly once, at the edge of your code, with `np.radians` and `np.degrees`. Mixing them
up is the most common bug in this project, and it is silent: `np.cos(90)` is a valid number, just the wrong
one.

The gripper is different again: 0 means closed and 100 means open, a percentage of its range rather than an
angle.

## Asking MuJoCo where the TCP is

MuJoCo can already compute the TCP's position for any joint angles. That makes it the reference you will
check your own code against. `mujoco.mj_kinematics` computes every frame's position and orientation from
the joint angles in `data.qpos`, without simulating any physics.

!!! question "Predict"

    At all-zero angles the arm sticks forward. Where will the TCP be if you then turn `shoulder_pan` to
    +90°: to the arm's left (+*y*) or its right (−*y*)? Will its height change?

**Run.**

```bash
uv run python lesson/code/mujoco_tcp.py
```

``` { .python title="lesson/code/mujoco_tcp.py" }
--8<-- "projects/p1_kinematics/lesson/code/mujoco_tcp.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/mujoco_tcp.txt"
```

**Explain.**

- At zero the TCP is 391&nbsp;mm forward and 246&nbsp;mm up: the arm is half raised, not lying flat, because
  zero is mid-range for every joint.
- A positive pan turns the arm to its **right** (−*y*), clockwise seen from above: the joint's axis, after the
  shoulder body's rotation, points down. Signs come from the model, not from intuition, which is why you
  check them.
- The height is unchanged and the distance from the pan axis (at *x* = 38.8&nbsp;mm) stays about 352.5&nbsp;mm: the
  pan joint swings the whole arm about a vertical axis.
- The home pose `(0, −60, 60, 35, 0)` folds the arm: the TCP comes 134&nbsp;mm closer and 126&nbsp;mm lower.

You now have the chain and a reference to check against. In the next chapter you compute the TCP yourself.
