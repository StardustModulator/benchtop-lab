---
title: Jacobians and inverse kinematics
description: What a manipulator Jacobian is, how its singular values reveal singular poses, and how damped least squares turns it into an inverse-kinematics solver that survives singularities and joint limits.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Concepts · Primer
{ .eyebrow }

# Jacobians and inverse kinematics

Forward kinematics maps joint angles to a tool position. Inverse kinematics goes the other way, and for
most arms the only practical route is to walk there in small steps, guided by the **Jacobian**: the
matrix that says how the tool moves when the joints move a little.
{ .lead }

## The Jacobian

For an arm with $n$ joints and forward kinematics $p = \mathrm{fk}(\theta)$, the **position Jacobian**
$J(\theta)$ is the 3 × $n$ matrix of partial derivatives $J_{kj} = \partial p_k / \partial \theta_j$.
For small joint changes,

$$
\Delta p \approx J(\theta)\, \Delta\theta .
$$

Three ways to compute it:

- **Finite differences** of your own `fk()`: column $j$ is
  $\big(\mathrm{fk}(\theta + h e_j) - \mathrm{fk}(\theta - h e_j)\big) / 2h$ with a small $h$ (about
  $10^{-6}$ radians). Simple, and as accurate as your `fk()`.
- **Geometrically**, for revolute joints: if joint $j$'s axis points along the unit vector $z_j$ through the
  point $o_j$ (both in the base frame, read off the forward-kinematics product), its column is
  $z_j \times (p - o_j)$. The tool moves on a circle around the joint's axis.
- **From a simulator**: MuJoCo's `mj_jacSite` returns it analytically.

The **rotation Jacobian** is even simpler for revolute joints: column $j$ is $z_j$, the joint's axis. Stack
it under the position Jacobian to control the tool's orientation as well as its position.

## Singular values and singularities

The singular value decomposition $J = U \Sigma V^\top$ factors the Jacobian into directions and gains: the
columns of $U$ are tool directions, and the singular value $\sigma_k$ is how far the tool moves along
direction $k$ per radian of the most effective joint motion. When the smallest singular value approaches
zero, some tool direction cannot be reached by any small joint motion: the arm is at a **singularity**.
The **condition number** $\sigma_\text{max} / \sigma_\text{min}$ measures how close.

Worked example, measured on the SO-101 in [P1, chapter 3](../projects/p1_kinematics/03-jacobians-and-singularities.md):
at the folded home pose the condition number is 5; with the arm stretched straight up (`elbow_flex` = −72°,
`wrist_flex` = 0, every link in line) it is 225, and the weak direction runs along the outstretched arm. A
straight arm cannot get longer until the elbow or the wrist bends.

## Inverse kinematics by damped least squares

To move the tool by the error $e = p_\text{target} - \mathrm{fk}(\theta)$, look for the joint step
$\Delta\theta$ that minimises

$$
\lVert J\,\Delta\theta - e \rVert^2 + \lambda^2 \lVert \Delta\theta \rVert^2 .
$$

The first term asks the step to fix the error; the second, weighted by the **damping** $\lambda$, asks it
to stay small. Setting the gradient to zero gives the **damped least-squares** (Levenberg–Marquardt) step

$$
\Delta\theta = J^\top \left( J J^\top + \lambda^2 I \right)^{-1} e .
$$

In terms of the singular values, each direction's gain becomes $\sigma / (\sigma^2 + \lambda^2)$ instead of
$1/\sigma$: for healthy directions ($\sigma \gg \lambda$) nothing changes, and near a singularity
($\sigma \to 0$) the gain falls to zero instead of exploding. That is why the damped step walks through
singular regions where the plain pseudo-inverse ($\lambda = 0$) jumps.

A complete solver repeats the step until the error is below a tolerance, clips the angles to the joint
limits after each step, gives up when the error stops shrinking, and **restarts** from other starting
angles when it gives up. On the SO-101, restarts are the difference between reaching 88&nbsp;% of reachable
targets to within 1&nbsp;cm and reaching all of them ([P1, chapter 4](../projects/p1_kinematics/04-inverse-kinematics.md)).

## Orientation targets

To also control the tool's orientation $R$ towards a target $R^\ast$, use the rotation error
$e_R = \tfrac{1}{2} \sum_{i=1}^{3} r_i \times r_i^\ast$, where $r_i$ and $r_i^\ast$ are the columns of $R$ and
$R^\ast$. It is zero when the frames agree and, for small differences, equals the axis times the angle of the
rotation still needed. Stack it under $e$ and the rotation Jacobian $J_R$ under the position Jacobian $J_p$,
both scaled by a weight $w$ (in metres per radian; $w = 0.1$ makes a radian count like 10&nbsp;cm):
$e = [\,p^\ast - p;\; w\, e_R\,]$, $J = [\,J_p;\; w\, J_R\,]$, and take the same damped step.

## Where it is used

- [P1 · Kinematics and a scripted expert](../projects/p1_kinematics/index.md), chapters 3–5.
- [Frames and transforms](frames-and-transforms.md), the primer before this one.
- S. R. Buss, [*Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least
  Squares methods*](https://www.math.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf), a short, clear survey.
- K. M. Lynch and F. C. Park, [*Modern Robotics*](https://hades.mech.northwestern.edu/index.php/Modern_Robotics),
  chapters 5 and 6.
