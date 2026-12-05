---
title: Frames and transforms
description: Coordinate frames, rotation matrices, quaternions and 4 × 4 homogeneous transforms, how they chain into forward kinematics, and the order and convention mistakes that break it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Concepts · Primer
{ .eyebrow }

# Frames and transforms

A robot arm is a chain of rigid parts, and every question about where something is ("where is the gripper?",
"where is the cube relative to the jaws?") is a question about **frames** and the **transforms** between
them. This primer defines both and shows how they chain.
{ .lead }

## Frames

A **frame** is an origin plus three perpendicular unit directions, *x*, *y* and *z*, following the
right-hand rule (curl the fingers of your right hand from *x* to *y*; your thumb points along *z*). A
position means nothing until you say which frame it is measured in. Benchtop Lab measures positions in the
SO-101's **base frame**: *x* forward, *y* to the arm's left, *z* up, in metres.

Every rigid part carries its own frame that moves with it. The SO-101's MJCF model gives each part's frame
relative to its parent's: a fixed position offset and a fixed rotation, plus a joint that turns it.

## Rotations

A **rotation matrix** $R$ is a 3 × 3 matrix whose columns are the child frame's *x*, *y* and *z* axes written
in the parent frame. It is orthonormal ($R^\top R = I$, so $R^{-1} = R^\top$) with determinant +1. A rotation
by angle $\theta$ about the *z* axis is

$$
R_z(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix}.
$$

A **quaternion** stores the same rotation in four numbers: rotating by $\theta$ about a unit axis $u$ is
$(w, x, y, z) = (\cos\tfrac{\theta}{2},\; u \sin\tfrac{\theta}{2})$. It is compact and avoids the
ambiguities of three-angle descriptions, which is why model files and datasets use it. Two conventions
exist: MuJoCo and Benchtop Lab write the scalar first, `w x y z`; SciPy and many robotics libraries write it
last, `x y z w`. Reading one as the other gives a different, still valid-looking rotation, so check which
one a library uses.

Worked example: a `pick_lift` cube reported with quaternion (0.766, 0, 0, 0.643) is turned about the vertical
($u = z$) by $\theta = 2 \operatorname{atan2}(0.643, 0.766) \approx 80°$.

## Homogeneous transforms

A **homogeneous transform** packs a rotation $R$ and a translation $p$ into one 4 × 4 matrix:

$$
T = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix},
\qquad
\begin{bmatrix} x_A \\ 1 \end{bmatrix} = T_{AB} \begin{bmatrix} x_B \\ 1 \end{bmatrix}.
$$

$T_{AB}$ takes a point's coordinates in frame $B$ to its coordinates in frame $A$: rotate by $R$, then shift
by $p$, the position of $B$'s origin in $A$. Its inverse is $\begin{bmatrix} R^\top & -R^\top p \\ 0 & 1
\end{bmatrix}$, cheaper and more accurate than a general matrix inverse.

## Chaining: forward kinematics

Transforms compose by multiplication, read from the outermost frame in:

$$
T_{AC} = T_{AB}\, T_{BC}.
$$

For a serial arm, each link contributes its fixed offset and then its joint's rotation, and the tool frame
adds one last fixed offset:

$$
T_\text{base,tool}(\theta) = \prod_{i=1}^{n} \Big( T^\text{offset}_i \, R_z(\theta_i) \Big)\, T^\text{tool}.
$$

That product is **forward kinematics**: joint angles in, tool pose out. Its last column holds the tool's
position. [P1, chapter 2](../projects/p1_kinematics/02-forward-kinematics.md) builds it for the SO-101 and
checks it against MuJoCo on 1,000 configurations.

## What goes wrong

- **Order.** Matrix products do not commute: $T_{AB} T_{BC} \ne T_{BC} T_{AB}$. Applying a joint rotation
  before its link's offset, or multiplying right to left, gives positions that are wrong by centimetres and
  differently at every pose.
- **Units.** `sin` and `cos` take radians. Degrees in their place are a silent error of tens of
  centimetres for an arm the size of the SO-101.
- **Quaternion order.** `w x y z` read as `x y z w` is a different rotation, not an error message.
- **The last offset.** The tool frame is usually not at the last joint. Forgetting its offset is a constant
  error equal to its length: 98.9&nbsp;mm on the SO-101.

## Where it is used

- [P1 · Kinematics and a scripted expert](../projects/p1_kinematics/index.md), chapters 1 and 2.
- [Jacobians and inverse kinematics](jacobians-and-ik.md), the next primer.
- K. M. Lynch and F. C. Park, [*Modern Robotics*](https://hades.mech.northwestern.edu/index.php/Modern_Robotics),
  chapter 3, for the full treatment of rigid-body motions.
