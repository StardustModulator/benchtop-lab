---
title: "P1 · 3. Jacobians and singularities"
description: The Jacobian says how far the gripper moves for a small turn of each joint. Compute it by finite differences, check it against MuJoCo, read its singular values, and find the SO-101's straight-elbow singularity.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 3 of 7
{ .eyebrow }

# Jacobians and singularities

Forward kinematics tells you where the gripper is. To move it somewhere else you need the next question:
if I turn each joint a little, which way and how far does the gripper move? The answer is a small matrix,
the Jacobian, and it is the engine of the inverse kinematics in chapter&nbsp;4.
{ .lead }

## The Jacobian

For the SO-101's position, the **Jacobian** $J(\theta)$ is a 3&nbsp;×&nbsp;5 matrix: one row per direction (*x*, *y*,
*z*), one column per arm joint. Column $j$ is the velocity of the TCP when joint $j$ turns at one radian per
second and the others are still. For small changes,

$$
\Delta p \approx J(\theta)\, \Delta\theta ,
$$

where $\Delta\theta$ is a small change of the five angles in radians and $\Delta p$ the resulting move of the
TCP in metres. The Jacobian changes with the pose: a shoulder turn moves the gripper further when the arm is
stretched out than when it is folded.

The simplest way to compute it uses only your `fk()`: nudge one joint by a tiny step $h$ each way and divide,

$$
J_{:,j} \approx \frac{\mathrm{fk}(\theta + h\,e_j) - \mathrm{fk}(\theta - h\,e_j)}{2h},
$$

a **central finite difference** ($e_j$ is 1 in place $j$ and 0 elsewhere). MuJoCo also computes the exact
Jacobian analytically, with `mj_jacSite`, which gives you something to check against.

## Singular values: how well the arm can move

Any matrix can be written as $J = U \Sigma V^\top$, its **singular value decomposition** (SVD). For the
Jacobian it has a physical meaning: the columns of $U$ are TCP directions, and each **singular value**
$\sigma_k$ in $\Sigma$ is how far the TCP moves in direction $k$ per radian of the best joint motion for it.
A position Jacobian of the SO-101 has three singular values, largest first.

- If the smallest one is close to zero, there is a direction the TCP can barely move in, whatever the joints
  do. That pose is near a **singularity**.
- The ratio $\sigma_1 / \sigma_3$ is the **condition number**: around 1–10 is healthy; hundreds means the
  arm is nearly stuck in one direction, and any solver that divides by the Jacobian will ask for huge joint
  moves there.

!!! question "Predict"

    The program below compares the folded home pose with the arm stretched out straight, reaching up:
    `elbow_flex` = −72° lines the lower arm up with the upper arm, and `wrist_flex` = 0 lines the gripper
    up with both. In which pose will the condition number
    be larger? In which direction will the TCP be stuck? And which joint moves the TCP least, in both
    poses?

**Run.**

```bash
uv run python lesson/code/jacobian.py
```

``` { .python title="lesson/code/jacobian.py" }
--8<-- "projects/p1_kinematics/lesson/code/jacobian.py"
```

```text
--8<-- "projects/p1_kinematics/lesson/code/jacobian.txt"
```

**Explain.**

- The finite differences agree with MuJoCo's analytic Jacobian to 10⁻⁶ at both poses, so a Jacobian built
  from your own `fk()` is good enough for IK.
- **Home is well conditioned** (5): the TCP can move in every direction. Its weakest direction is roughly
  along *x*, towards and away from the base.
- **The stretched arm is near a singularity** (225): the smallest singular value is 0.002&nbsp;m per radian,
  and its direction (0.25, 0, 0.97) runs along the outstretched arm. With every link in line, no small joint
  motion makes the arm longer. To move the TCP along the arm, the elbow or the wrist must bend first, which a
  solver that only looks at the local Jacobian does badly. Bending either one moves the pose away
  from the singularity, and the smallest singular value grows again.
- **`wrist_roll` barely moves the TCP**: 0.2&nbsp;mm per degree, because the TCP sits only 12&nbsp;mm off the
  roll axis. Rolling the wrist turns the jaws around the cube; it hardly moves the point between them. Five
  joints control a three-number position, so the arm has spare freedom, and the roll is nearly pure spare.
- **A degree is several millimetres**: 2–7&nbsp;mm at the TCP for one degree of a shoulder or elbow joint.
  Remember this number in chapter&nbsp;7: a servo that settles one degree off misplaces the gripper by
  millimetres, against a cube only 30&nbsp;mm wide.

## Joint limits

Every joint stops at its limit (the ranges in chapter&nbsp;1). The real servos stop there too. A solver that
ignores the limits may "solve" a target with an angle the arm cannot reach; one that respects them can get
stuck pressed against a limit while the target is still some way off. Chapter&nbsp;4 measures how often that
happens, and fixes it.

## Your turn: `jacobian()`

In `starter/p1/kinematics.py`, complete `jacobian(q_deg)`: the 3 × 5 position Jacobian at `q_deg`, in
**metres per radian** (it is a derivative with respect to radians, even though the input is in degrees),
computed with central differences of your own `fk()`. A step of $h = 10^{-6}$&nbsp;rad works well.
The starter's tests compare it with MuJoCo's `mj_jacSite` at random poses:
`uv run pytest starter/tests/test_kinematics.py -q -k jacobian`.
