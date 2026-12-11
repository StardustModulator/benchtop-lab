---
title: "P1 · 4. Inverse kinematics"
description: Invert forward kinematics with damped least squares, respect the joint limits, add restarts, and measure your solver on 200 reachable targets against Benchtop Lab's reference and the mink library.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 4 of 7
{ .eyebrow }

# Inverse kinematics

**Inverse kinematics** (IK) is forward kinematics run backwards: given where you want the TCP, find joint
angles that put it there. There is no tidy formula for the SO-101, so you will search for the angles, one
Jacobian step at a time.
{ .lead }

## Why there is no single answer

Five joints control a three-number position, so most reachable targets have infinitely many solutions (roll
the wrist, or reach with the elbow up or down). Some targets have none: too far, or behind the base. An IK
solver therefore returns *one* good solution, starting from a guess, and must say when it failed.

## Damped least squares

Start from a guess $\theta$ and compute the **error** $e = p_\text{target} - \mathrm{fk}(\theta)$. Chapter&nbsp;3
said $\Delta p \approx J \Delta\theta$, so you want a step $\Delta\theta$ with $J\,\Delta\theta \approx e$.
The **damped least-squares** (DLS) step is

$$
\Delta\theta = J^\top \left( J J^\top + \lambda^2 I \right)^{-1} e ,
$$

where $\lambda$ is a small **damping** constant (try 0.01 to 0.05, in metres per radian, the units of the singular values). Without damping
($\lambda = 0$) this is the pseudo-inverse step, which takes the smallest joint move that fixes the error
exactly; near a singularity it asks for enormous moves, because it divides by a nearly-zero singular value.
The damping trades a little accuracy per step for steps that stay small, so the solver walks past
singularities instead of jumping. The [Jacobians and inverse kinematics](../../concepts/jacobians-and-ik.md)
primer shows where the formula comes from.

One solve repeats a simple loop:

```mermaid
flowchart LR
  accTitle: One damped least-squares solve
  accDescr: Start from a guess. Compute the error between the target and fk of the current angles. If it is below the tolerance, stop with success. Otherwise compute the Jacobian, take a damped least-squares step, clip the angles to the joint limits and loop. Stop with failure after too many iterations or when the error stops shrinking.
  S[start angles] --> E["error e = target − fk(θ)"]
  E -->|"‖e‖ < 0.1 mm"| OK[converged]
  E --> J["J = jacobian(θ)"]
  J --> D["Δθ = Jᵀ(JJᵀ + λ²I)⁻¹e"]
  D --> C["θ ← clip(θ + Δθ, limits)"]
  C --> E
  E -->|"no progress or too many steps"| F[stalled]
```

**Clipping** to the joint limits after every step keeps the answer one the arm can reach. It also creates
the main failure mode: a joint pinned at its limit while the error is still large, with every further step
pushing into the limit. The cure is a **restart**: try again from a different start, for example random
angles inside the limits, and keep the best result.

## How it is checked

The checker draws 200 **reachable** targets (the TCP of random configurations inside the limits, so a
solution always exists), solves each from the home pose `(0, −60, 60, 35, 0)` and measures the distance from
the reached TCP to the target. Pass needs a median under 5&nbsp;mm and at least 95&nbsp;% of the targets
within 1&nbsp;cm. The median is a sanity check; the 1&nbsp;cm share is the bar that tells solvers apart.

!!! question "Predict"

    Benchtop Lab measured three solvers on exactly these 200 targets: its own DLS with restarts, mink, and
    the same DLS allowed only one attempt from the home pose. Which one misses the 95&nbsp;% bar, and by
    roughly how much?

**Run.** The calibration script runs the protocol on the reference solvers (from the project folder; it
takes a few seconds):

```bash
uv run python ../../tools/calibrate_kinematics.py --out outputs/p1-kinematics.json
```

```text
…
  "solvers": {
   "dls": {
    "count": 200,
    "median_mm": 0.005599,
    "p95_mm": 0.08267,
    "max_mm": 0.09464,
    "within_1cm": 1.0,
    "converged": 200,
    "seconds": 0.83
   },
   "mink": {
    "count": 200,
    "median_mm": 0.001485,
    "p95_mm": 0.082,
    "max_mm": 0.09457,
    "within_1cm": 1.0,
    "converged": 200,
    "seconds": 0.63
   },
   "dls_one_attempt": {
    "count": 200,
    "median_mm": 0.009453,
    "p95_mm": 66.27,
    "max_mm": 147.7,
    "within_1cm": 0.88,
    "converged": 174,
    "seconds": 0.56
   }
…
```

(The end of the JSON it prints, as recorded when the thresholds were calibrated in
[`p1-kinematics.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p1-kinematics.json).
Your errors will match; your `seconds`, the time each solver took for all 200 targets, will not, because it
depends on the machine.)

**Explain.**

- With restarts, DLS reaches every target to under 0.1&nbsp;mm, its stopping tolerance. mink does the same.
- With **one attempt**, the median is still tiny (most targets are easy) but 12&nbsp;% end more than 1&nbsp;cm
  away, and the worst by 15&nbsp;cm: 26 solves stalled. That is 88&nbsp;%, below the 95&nbsp;% bar. Those
  solves did not crash or diverge; they stalled, the step no longer reducing the error before it reached the
  tolerance, as a solver does when clipping holds a joint at its limit or it settles in a local minimum. Restarts are what
  turn a solver that usually works into one that passes.
- This is why P1 grades the share within 1&nbsp;cm and not the median: the median of a solver that silently
  gives up 12&nbsp;% of the time looks perfect.

## Your turn: `ik()`

In `starter/p1/ik.py`, complete `ik(target_m, start_deg, rotation=None)`. Leave `rotation` unused for now:
chapter&nbsp;5 adds the orientation target.

- **Input:** a target position in metres in the base frame, shape `(3,)`, and five start angles in degrees.
- **Output:** a NumPy array of five joint angles in degrees, shape `(5,)`, inside the joint limits, whose `fk()` is as close to the target
  as you could get. Always return your best attempt, even when it is not within tolerance.
- **Use:** your own `fk()` and `jacobian()`, the DLS step, clipping to the limits, a tolerance of 0.1&nbsp;mm,
  an iteration cap, and restarts from random starts drawn from a `numpy.random.Generator` with a fixed seed
  (so the same target always gives the same answer). The starter gives you working values at the top of
  `starter/p1/ik.py`: `DAMPING = 0.02`, a step capped at `MAX_STEP_DEG = 15` degrees per joint,
  `MAX_ITERATIONS = 150` and `RESTARTS = 10`.

Then try a target that cannot be reached, such as 1&nbsp;m in front of the base, and check that your solver
stops and returns its closest attempt instead of looping forever. `uv run pytest starter/tests/test_ik.py -q`
tries both (its rotation test is skipped until you write chapter&nbsp;5's `frames()`).

## A library solver: mink

[mink](https://github.com/kevinzakka/mink) solves the same problem as a small **quadratic program** at each
step: it minimises the error while treating the joint limits as hard constraints, instead of clipping
afterwards. On these targets it is as accurate as DLS with restarts, as the table shows. It is installed with
the development tools (`uv sync --all-packages --all-groups --extra cpu`, the
[install guide](../../start/install.md)'s command with the CPU build of PyTorch), as the optional extra `benchtop-sim[mink]`:
one of its own dependencies, the QP solver interface `qpsolvers`, is licensed under the LGPL, so Benchtop Lab
keeps it out of the default install.

Benchtop Lab's comparison solver is `benchtop_sim.ik_mink.MinkIK`. Read its `_tasks` method: it builds a
`mink.FrameTask` for the TCP site, the same target you gave your DLS solver. As an ungraded exercise, solve
ten of your targets with both and compare the errors and the angles: do the two solvers pick the same
solution? Usually not, and both are right.
