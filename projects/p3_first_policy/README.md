<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P3 · Your first policy

By the end of this project you will have trained two policies that pick up a cube and place it in a box, an
MLP and ACT, measured how often each succeeds on seeds it has never seen, and explained why a tiny training
loss does not mean a working policy.

| Budget | |
| --- | --- |
| Time | 6–9&nbsp;hours, of which about 3½&nbsp;hours is computing you can leave running, plus about 2¼&nbsp;hours if the hand-in grade films failures (measured on a shared 8-core machine; a 4-core laptop may need longer) |
| Compute | A CPU with 4 or more cores and 8&nbsp;GB of memory; no GPU |
| Prerequisites | P0 (install, datasets); Python; the idea of a loss function |
| Graded on | The better policy's Wilson lower bound ≥ 0.30 on 100 exam seeds of `pick_place` |

## Learning objectives

1. Train a behaviour-cloning MLP and an ACT policy from joint state and object poses with `lerobot-train`,
   and explain behaviour cloning as supervised learning.
2. Read a dataset's normalization statistics and explain what the policy sees as input.
3. Grade a policy on held-out seeds and interpret its success rate, 95% interval, stage funnel and failure
   categories.
4. Diagnose compounding error from a grade, and explain how noise-injected demonstrations, action chunking
   and temporal ensembling change it.
5. Compare two policies with an interval for their difference, and design a data-scaling experiment with
   predictions recorded before it runs.

The rubric grades training and grading (objectives 1 and 3) through the exam, and comparing and the
scaling experiment (5) through the comparison, the scaling files and the reflections, which also draw on
compounding error (4). Objective 2, temporal ensembling and behaviour cloning as supervised learning are
practised in the predict–explain blocks and are not graded.

## The lesson

Read it on the docs site (Projects › P3) or here:

1. [Demonstrations and what the policy sees](lesson/01-demonstrations.md)
2. [Train an MLP](lesson/02-train-an-mlp.md)
3. [Grade it and read the report](lesson/03-grade-and-read-the-report.md)
4. [Compounding error](lesson/04-compounding-error.md)
5. [Action chunking and ACT](lesson/05-action-chunking-and-act.md)
6. [Compare the two on the exam](lesson/06-compare-on-the-exam.md)
7. [The scaling experiment](lesson/07-scaling-experiment.md)
8. [Hand-in](lesson/08-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

Work in this folder. What you produce goes to `outputs/`, your written answers to `reflections.md`; git
ignores both.

| File | From | Graded for |
| --- | --- | --- |
| `outputs/train/mlp/` | `lerobot-train`, chapter 2 | Pass (the better of the two), Merit |
| `outputs/train/act/` | `lerobot-train`, chapter 5 | Pass (the better of the two), Merit |
| `outputs/scaling.json`, `outputs/scaling.svg` | `starter/scaling.py`, chapter 7 | Merit (the grader measures `scaling_sizes` and `scaling_predicted` from them and the runs in `outputs/scaling/`) |
| `reflections.md` | sections `exam_comparison`, `scaling_prediction` and `scaling_explanation` | Merit, Distinction |

Grade both policies in one run from this folder:

```bash
MUJOCO_GL=egl uv run benchtop grade . \
  --policy mlp=outputs/train/mlp/checkpoints/last/pretrained_model \
  --policy act=outputs/train/act/checkpoints/last/pretrained_model
```

The grade criteria are in [`rubric.yaml`](rubric.yaml). Pass is calibrated against measured reference runs
(ADR-048, ADR-055; evidence in `baselines/calibration/`); Merit and Distinction reward the comparison, the
experiment and the written analysis, with no success bar beyond Pass on a CPU.

## In this folder

| Path | What it is |
| --- | --- |
| `lesson/` | The chapters (CC BY 4.0), rendered on the docs site |
| `rubric.yaml` | What `benchtop grade` runs and the thresholds |
| `starter/` | Your starting point: `reflections.md` (copy it to this folder) and `scaling.py`, the chapter 7 script |
| `solution/` | The reference `reflections.md` (instructors; it quotes the reference run's numbers) |
| `reference/` | The reference run, recorded: the scaling experiment and the official grade that earned Distinction (see its README) |
| `tests/` | Tests that keep the rubric, the lesson, the starter code and the evidence consistent |

Starter code, the reference solution and the scaling script arrive with the project's second part.
