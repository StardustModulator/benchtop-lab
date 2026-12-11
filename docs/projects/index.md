---
title: Projects
description: The nine graded Benchtop Lab projects, what each teaches and how it is graded.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Projects

Nine projects, each with a written lesson, starter code, exercises and a rubric. Every project ends with a
report card: a success rate with a confidence interval, a robustness profile and a gallery of failures.
{ .lead }

!!! info "Being written, one project at a time (milestones M7–M9)"

    [P0 · Setup and tour](p0_setup/index.md) has its lesson, quiz and rubric, and
    [P1 · Kinematics and a scripted expert](p1_kinematics/index.md),
    [P2 · Demonstrations that teach](p2_demonstrations/index.md),
    [P3 · Your first policy](p3_first_policy/index.md),
    [P4 · Seeing is believing](p4_seeing_is_believing/index.md),
    [P5 · When averaging fails](p5_when_averaging_fails/index.md),
    [P6 · Language in the loop](p6_language_in_the_loop/index.md),
    [P7 · Debugging clinic](p7_debugging_clinic/index.md) and
    [P8 · Real arm capstone](p8_real_arm/index.md) have their lessons and rubrics; their starter
    code and automatic checkers come next. The other rows are the plan the lessons will follow. Thresholds that depend on a
    trained policy are confirmed against measured reference runs, and marked provisional until then.

| # | Project | You learn | Graded on | Compute |
| --- | --- | --- | --- | --- |
| P0 | [Setup and tour](p0_setup/index.md) | The SO-101, LeRobot conventions, simulated robots | Doctor passes, valid teleoperation dataset, tour quiz | Any laptop |
| P1 | [Kinematics and a scripted expert](p1_kinematics/index.md) | Frames, forward and inverse kinematics, Jacobians, why a hand-written expert is brittle | FK and IK accuracy, scripted pick success on held-out seeds | Any laptop |
| P2 | [Demonstrations that teach](p2_demonstrations/index.md) | LeRobotDataset v3, teleoperation, coverage and consistency, trimming and filtering | Doctor ≥ 90 with no errors, coverage ≥ 80&nbsp;%, three planted problems found | Any laptop |
| P3 | [Your first policy](p3_first_policy/index.md) | Behaviour cloning, compounding error, action chunking (ACT) | The better of two policies' lower bound on 100 exam seeds, a scaling experiment | CPU |
| P4 | [Seeing is believing](p4_seeing_is_believing/index.md) | Vision policies, augmentation, robustness | Nominal and perturbation suites | GPU or free cloud |
| P5 | [When averaging fails](p5_when_averaging_fails/index.md) | Multimodal demonstrations, Diffusion Policy and ACT | Success, mode coverage and a collision comparison | GPU or free cloud |
| P6 | [Language in the loop](p6_language_in_the_loop/index.md) | Fine-tuning a small vision-language-action model (SmolVLA) | Success per instruction | GPU or free cloud |
| P7 | [Debugging clinic](p7_debugging_clinic/index.md) | Diagnosing broken data, calibration, cameras, normalisation | Correct diagnoses with evidence, and fixes that restore success | CPU |
| P8 | [Real arm capstone](p8_real_arm/index.md) (optional) | Calibration, sim-to-real transfer, honest real-world evaluation | Calibration < 3°, a doctor-checked real dataset, ≥ 13 of 20 filmed trials on the grid mat; zone map; sim vs real | Your SO-101 + a GPU for training |

## How grading works

Each project has four grades: Fail, Pass, Merit and Distinction. A threshold is compared with the **lower bound
of the 95% [Wilson score interval](../concepts/wilson-interval.md)** on held-out exam seeds, not with the raw
success rate, so a lucky run of ten episodes cannot earn a grade. The full specification is in the
[plan](../PLAN.md).
