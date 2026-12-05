<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P1 · Kinematics and a scripted expert

By the end of this project you will have written the geometry that turns the SO-101's joint angles into a
gripper position and back, and a hand-written finite-state-machine expert that picks up a cube on 100 seeds
it has never seen. Then you will break it on purpose and explain why it broke.

| Budget | |
| --- | --- |
| Time | 10–14&nbsp;hours: chapters 1–4 about 4–5, chapter 5 about 4–6, chapters 6–7 about 2–3 |
| Compute | Any laptop; no GPU |
| Prerequisites | P0; Python and NumPy; school trigonometry |
| Graded on | FK within 1&nbsp;mm, IK 95&nbsp;% within 1&nbsp;cm, expert `pick_lift` lower bound ≥ 0.85 on 100 exam seeds |

## Learning objectives

1. Implement forward kinematics for the SO-101 from its MJCF model and verify it against MuJoCo to under a
   millimetre.
2. Compute the arm's Jacobian, use it in your inverse kinematics, and read from its singular values when a
   pose is close to singular.
3. Implement inverse kinematics with damped least squares, and measure its accuracy on 200 reachable
   targets.
4. Design a finite-state-machine expert for `pick_lift` and measure its success rate with an interval on
   held-out seeds, nominal and under perturbations.
5. Diagnose why a hand-written expert fails under action noise, from the report card's evidence.

## The lesson

Read it on the docs site (Projects › P1) or here:

1. [Frames and the kinematic chain](lesson/01-frames-and-the-chain.md)
2. [Forward kinematics](lesson/02-forward-kinematics.md)
3. [Jacobians and singularities](lesson/03-jacobians-and-singularities.md)
4. [Inverse kinematics](lesson/04-inverse-kinematics.md)
5. [Design a state-machine expert](lesson/05-design-a-state-machine.md)
6. [Grade your expert](lesson/06-grade-your-expert.md)
7. [When the expert breaks](lesson/07-when-the-expert-breaks.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

Work in this folder. Your code goes in `starter/p1/`; runs go to `outputs/` and your written answers to
`reflections.md`. Git ignores `outputs/`, `reflections.md` and `checks.json`.

| File | What | Graded for |
| --- | --- | --- |
| `starter/p1/kinematics.py` | `fk(q_deg)`, `jacobian(q_deg)` | Pass (`fk_max_error_mm` < 1; `jacobian()` is not checked on its own, your `ik()` uses it) |
| `starter/p1/ik.py` | `ik(target_m, start_deg, rotation=None)` | Pass (`ik_median_error_mm` < 5, `ik_within_1cm` ≥ 0.95) |
| `starter/p1/expert.py` | `PickLiftFSM` | Pass (`nominal`), Merit (`mass`, `friction`) |
| `checks.json` | `uv run python tools/check_kinematics.py`: the project's checker, from your `fk()` and `ik()` | Pass |
| `reflections.md` | section `failure_modes` | Distinction |

The grade criteria are in [`rubric.yaml`](rubric.yaml); every threshold is calibrated against measured
references (ADR-047, `baselines/calibration/thresholds.json`).

## In this folder

| Path | What it is |
| --- | --- |
| `lesson/` | The chapters (CC BY 4.0), rendered on the docs site |
| `lesson/code/` | The programs the lesson runs, each with its recorded output (`.txt`) |
| `lesson/figures/` | The lesson's figures, drawn by `tools/make_figures.py` from the model and the evidence |
| `rubric.yaml` | What is graded and the thresholds |
| `practice.yaml` | Your practice runs on validation seeds: nominal, action noise and latency (chapters 5 and 7) |
| `evidence/` | The measured runs the lesson's numbers come from, and `noise-sweep.yaml`, which reproduces chapter&nbsp;7's recorded sweep |
| `starter/` | Your package `p1/` with numbered TODOs, its tests (`uv run pytest starter/tests -q`) and a README |
| `solution/` | The reference hand-in, for instructors: a finished `p1/`, its `checks.json` and a failure analysis |
| `reference/` | The reference hand-in's recorded checker output, practice run and Distinction grade (`results.json`) |
| `tools/` | `check_kinematics.py`, the checker that writes `checks.json`; `make_figures.py`, which redraws the figures |
| `conftest.py` | Keeps `starter/tests` out of the repository's own test run (they fail until you finish the TODOs) |
| `tests/` | Checks that the rubric, lesson, programs and evidence stay consistent |
