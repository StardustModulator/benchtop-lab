---
title: "P1 · Kinematics and a scripted expert"
description: Compute where the SO-101's gripper is from its joint angles, invert that with damped least squares, and write a finite-state-machine expert that picks up a cube on 100 unseen seeds, then find out how it breaks.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P1 · Laptop path
{ .eyebrow }

# Kinematics and a scripted expert

By the end of this project you will have written the geometry that turns six joint angles into a gripper
position and back, and a hand-written controller that picks up a cube on 100 seeds it has never seen. Then
you will break it on purpose and explain why it broke.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>10–14&nbsp;hours: chapters 1–4 about 4–5, chapter 5 about 4–6, chapters 6–7 about 2–3</dd>
<dt>Compute</dt><dd>Any laptop; no GPU; state-only simulation, with camera rendering only for the failure videos of practice and graded runs (add <code>--no-videos</code> to skip them)</dd>
<dt>Prerequisites</dt><dd>P0; Python and NumPy arrays; school trigonometry (sine, cosine, vectors)</dd>
<dt>You hand in</dt><dd><code>starter/p1/</code> (your fk, ik and expert) · <code>checks.json</code> · <code>reflections.md</code> · a graded run</dd>
<dt>Graded on</dt><dd>FK &lt; 1&nbsp;mm, IK 95&nbsp;% within 1&nbsp;cm, expert lower bound ≥ 0.85 on 100 exam seeds</dd>
</dl>

## What you will be able to do

1. **Implement** forward kinematics for the SO-101 from its MJCF model and **verify** it against MuJoCo to
   under a millimetre.
2. **Compute** the arm's Jacobian, use it in your inverse kinematics, and **read** from its singular values
   when a pose is close to singular (practised in chapter&nbsp;3, not graded).
3. **Implement** inverse kinematics with damped least squares, and **measure** its accuracy on 200
   reachable targets.
4. **Design** a finite-state-machine expert for `pick_lift` and **measure** its success rate with an interval
   on held-out seeds, nominal and under perturbations.
5. **Diagnose** why a hand-written expert fails under action noise, from the report card's evidence.

## The chapters

Work through them in order. Chapters 1–4 build the geometry, 5–7 the expert.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Frames and the kinematic chain](01-frames-and-the-chain.md) | the chain, read from the MJCF |
| 2 | [Forward kinematics](02-forward-kinematics.md) | `fk()` |
| 3 | [Jacobians and singularities](03-jacobians-and-singularities.md) | `jacobian()` |
| 4 | [Inverse kinematics](04-inverse-kinematics.md) | `ik()` |
| 5 | [Design a state-machine expert](05-design-a-state-machine.md) | `PickLiftFSM` |
| 6 | [Grade your expert](06-grade-your-expert.md) | a report card |
| 7 | [When the expert breaks](07-when-the-expert-breaks.md) | `reflections.md`, the hand-in |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command runs from the project folder, `projects/p1_kinematics/` in your copy of the repository.
The programs the lesson runs are in `lesson/code/`; each prints exactly the output shown on its page (a test
keeps them in step). Your own code goes in the starter package `starter/p1/`:

| File | You write | Checked by |
| --- | --- | --- |
| `starter/p1/kinematics.py` | `fk(q_deg)`, `jacobian(q_deg)` and `frames(q_deg)` (chapter&nbsp;5) | 1,000 random configurations against MuJoCo |
| `starter/p1/ik.py` | `ik(target_m, start_deg, rotation=None)` → five angles in degrees, shape `(5,)` | 200 reachable targets |
| `starter/p1/expert.py` | the class `PickLiftFSM` | `benchtop grade` on 100 exam seeds per suite |

Each file marks your work with numbered TODOs (1 to 6, in the order the chapters reach them). TODOs 1–4
raise an error naming the TODO until you complete them; TODO 5 adds the rotation target inside the same
`ik()` as TODO 3, so it has no error of its own; TODO 6, the expert, holds the arm still so practice and grade
runs work from day one; `starter/README.md` lists what is given and what is yours.
`uv run pytest starter/tests -q` runs the starter's own tests, and `uv run python tools/check_kinematics.py` measures your `fk()` and `ik()` into `checks.json`
(chapter&nbsp;6).

Angles go in and out in **degrees**, the units LeRobot and the robot use (see
[SO-101 conventions](../../start/conventions.md)); positions are in **metres** in the arm's base frame.
Your written answers go in `reflections.md` beside `rubric.yaml`; git ignores it, `checks.json` and
`outputs/`, so nothing you write or run is committed by accident.

```bash
cd projects/p1_kinematics
mkdir -p outputs
```

## How P1 is graded

Grades are cumulative: Merit needs Pass, Distinction needs Merit. A success rate counts by the lower bound of
its 95&nbsp;% [Wilson interval](../../concepts/wilson-interval.md) on 100 exam seeds, so a lucky streak
cannot pass.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | `fk()` within 1&nbsp;mm of MuJoCo on every one of 1,000 random configurations | `checks.json`: `fk_max_error_mm` &lt; 1 |
| | `ik()` with a median error under 5&nbsp;mm on 200 targets | `ik_median_error_mm` &lt; 5 |
| | … and at least 95&nbsp;% of those targets within 1&nbsp;cm | `ik_within_1cm` ≥ 0.95 |
| | Your expert succeeds on `pick_lift`: lower bound ≥ 0.85 (at least 92 of 100) | suite `nominal` |
| Merit | Pass, plus the same expert with the cube up to 2× heavier or lighter: lower bound ≥ 0.70 | suite `mass` |
| | … and with the friction changed: lower bound ≥ 0.70 | suite `friction` |
| Distinction | Merit, plus an analysis of your expert's failures under action noise (≥ 200&nbsp;words) | `reflections.md`, section `failure_modes` |

The exact rules are in [`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p1_kinematics/rubric.yaml).
These thresholds are calibrated, not provisional: each was measured against Benchtop Lab's own solutions and
against known bugs ([calibration evidence](https://github.com/StardustModulator/benchtop-lab/tree/main/baselines/calibration)).

## Further reading

- [Frames and transforms](../../concepts/frames-and-transforms.md) and
  [Jacobians and inverse kinematics](../../concepts/jacobians-and-ik.md), the two concept primers this
  project uses.
- K. M. Lynch and F. C. Park, [*Modern Robotics*](https://hades.mech.northwestern.edu/index.php/Modern_Robotics)
  (free online), chapters 3–6: rigid motions, forward kinematics, velocity kinematics, inverse kinematics.
- S. R. Buss, [*Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least
  Squares methods*](https://www.math.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf), the clearest short
  account of damped least squares.
- The [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/modeling.html) on bodies, joints and
  sites, and [mink](https://github.com/kevinzakka/mink), the IK library chapter 4 compares against.
- The [Hugging Face Robotics Course](https://huggingface.co/learn/robotics-course/unit0/1), for where scripted
  experts fit among the ways of getting a robot to act.
