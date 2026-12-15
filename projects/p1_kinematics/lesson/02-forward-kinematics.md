---
title: "P1 · 2. Forward kinematics"
description: Compose the SO-101's fixed offsets and joint rotations into homogeneous transforms, implement fk() from the MJCF model, check it against MuJoCo on 1,000 random configurations, and recognise the three classic bugs by their size.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 2 of 7
{ .eyebrow }

# Forward kinematics

**Forward kinematics** (FK) answers one question: given the joint angles, where is the tool-centre point?
In this chapter you answer it yourself, link by link, and prove your answer agrees with MuJoCo to under a
millimetre.
{ .lead }

## One link is one transform

A **homogeneous transform** is a 4&nbsp;×&nbsp;4 matrix that packs a rotation $R$ (3&nbsp;×&nbsp;3) and a translation $p$
(3 numbers) together, so that moving a point from a child frame into its parent frame is one matrix product:

$$
T = \begin{bmatrix} R & p \\ 0\;0\;0 & 1 \end{bmatrix},
\qquad
\begin{bmatrix} x_\text{parent} \\ 1 \end{bmatrix} = T \begin{bmatrix} x_\text{child} \\ 1 \end{bmatrix}.
$$

Transforms chain by multiplication: if $T_{AB}$ places frame $B$ in frame $A$ and $T_{BC}$ places $C$ in $B$,
then $T_{AC} = T_{AB}\,T_{BC}$. For each body of the SO-101, two transforms happen in order:

1. the **fixed offset** from its parent, from the MJCF's `pos` and `quat` (chapter&nbsp;1);
2. the **joint rotation**: a rotation by the joint angle $\theta$ about the body's own *z* axis,

$$
R_z(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix}.
$$

So the whole arm is a product of ten transforms (an offset and a rotation for each of five bodies), followed
by the TCP site's own fixed offset:

$$
T_\text{base,TCP}(\theta) = \prod_{i=1}^{5} \Big( T^\text{offset}_i \, R_z(\theta_i) \Big) \; T^\text{site}.
$$

The TCP's position is the last column of that product, its first three numbers. The
[Frames and transforms](../../concepts/frames-and-transforms.md) primer explains quaternions and why the
order of the product matters.

!!! question "Predict"

    The program below builds the first two links by hand with `pan = 30°` and `lift = −45°`, then asks
    MuJoCo for the same frame. Do you expect an exact match, a match to about a millimetre, or a mismatch?

**Run.**

```bash
uv run python lesson/code/first_link.py
```

``` { .python title="lesson/code/first_link.py" }
--8<-- "projects/p1_kinematics/lesson/code/first_link.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/first_link.txt"
```

**Explain.** They agree to the last printed digit, and the rotations agree to better than 10⁻¹², the size of
floating-point rounding, not of a modelling difference. MuJoCo does exactly this product; there is no hidden physics in
kinematics. `mujoco.mju_quat2Mat` turns the MJCF's `w x y z` quaternion into a rotation matrix, so you never
have to write that conversion yourself.

## Your turn: `fk()`

Open `starter/p1/kinematics.py` and complete `fk(q_deg)`:

- **Input:** the five arm joint angles in degrees, in the order `shoulder_pan, shoulder_lift, elbow_flex,
  wrist_flex, wrist_roll`.
- **Output:** the TCP position in metres in the base frame, a NumPy array of shape `(3,)`.
- **Rules:** read every offset, quaternion and the TCP site from the model (the arrays `model.body_pos`,
  `model.body_quat`, `model.site_pos`, `model.site_quat`, or per name, as the starter does,
  `MODEL.body(name).pos` and `MODEL.site(TCP_SITE).quat`); do not call `mj_kinematics` or any other MuJoCo
  function that computes frames for you. Matrix helpers such as `mju_quat2Mat` are fine.

Extend `first_link.py`'s loop to all five bodies, then apply the TCP site's offset. Convert the degrees to
radians once, at the top. The starter's tests check it against MuJoCo:

```bash
uv run pytest starter/tests/test_kinematics.py -q -k fk
```

## How it is checked

The project's checker draws 1,000 configurations uniformly inside the joint limits from a fixed seed, asks
your `fk()` and MuJoCo for the TCP, and reports the **largest** distance between them as `fk_max_error_mm`.
Pass needs it below 1&nbsp;mm. Benchtop Lab's own reference implementation scores 2.9 × 10⁻¹³&nbsp;mm on the
same protocol ([calibration record](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p1-kinematics.json)),
so 1&nbsp;mm leaves plenty of room for your own arithmetic. It uses the largest error, not the average,
because a bug that only shows at a few poses (a sign error in one joint near its limit) still breaks a robot.

## Three classic bugs, measured

An FK bug almost never crashes. It gives a plausible position in the wrong place. The size of the error is
the clue to which bug you have.

!!! question "Predict"

    Rank these by how far off they put the TCP: (a) stopping at the gripper body's origin and forgetting the
    TCP site's offset; (b) passing degrees where radians are expected; (c) swapping the `shoulder_lift` and
    `elbow_flex` angles.

**Run.** This program imitates each bug with MuJoCo on 1,000 random configurations, so its numbers are what
your `fk()` would score with that bug:

```bash
uv run python lesson/code/fk_bugs.py
```

``` { .python title="lesson/code/fk_bugs.py" }
--8<-- "projects/p1_kinematics/lesson/code/fk_bugs.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/fk_bugs.txt"
```

**Explain.**

- **Missing tool offset:** the error is the same, 98.9&nbsp;mm, for every configuration: the length of the
  site's offset (chapter&nbsp;1's 98.1&nbsp;mm down and 12.0&nbsp;mm across, 98.9&nbsp;mm combined). A constant
  error of about 10&nbsp;cm is this bug's fingerprint.
- **Degrees as radians:** errors of 37&nbsp;cm typical and up to 82&nbsp;cm, more than the arm's whole reach. An
  angle of 60 "radians" is almost ten full turns, so the arm points somewhere unrelated. A nonsense position
  far from anything nearby means a units bug.
- **Swapped joints:** errors of 12&nbsp;cm typical, up to 23&nbsp;cm, and they vary with the pose. Varying
  errors of several centimetres mean the right pieces combined in the wrong order or with a wrong sign.

None of these would pass, and each fails by two to three orders of magnitude, which is why a 1&nbsp;mm bar
separates right from wrong so cleanly.

## Check yourself

Before moving on, compare your `fk()` with `mujoco_tcp.py`'s three poses from chapter&nbsp;1. At zero you
should get (391.4, −1.0, 246.3)&nbsp;mm. If you do not, the [Common failures](common-failures.md#fk-is-off-by-about-10-cm)
page lists the symptoms above and their fixes.
