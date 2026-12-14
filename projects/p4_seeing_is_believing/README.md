<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P4 · Seeing is believing

Train LeRobot's ACT from the `front` and `wrist` cameras and the joint state, with no object poses; use
image augmentation; measure robustness to lighting, camera pose and distractors on held-out seeds; and find
out, with an ablation, what the wrist camera is worth.

| Budget | |
| --- | --- |
| Time | 6–8&nbsp;hours of your attention, plus a day or two of unattended runs (two trainings of about 4&nbsp;hours each and the exam grade; estimates, provisional) |
| Compute | A free GPU notebook (Kaggle or Colab, T4); the CPU path works but is very slow |
| Prerequisites | P3 (behaviour cloning, ACT, reading an interval) |
| Graded on | Nominal success, robustness under three visual perturbations, a wrist-camera ablation |

## Learning objectives

1. Explain how a visual encoder turns a camera image into the tokens ACT attends to, and why images are
   normalised with ImageNet's statistics.
2. Train ACT from two cameras and the joint state, with LeRobot's image augmentation, on a free GPU notebook.
3. Measure a policy's robustness to lighting, camera pose and distractors on held-out seeds, and tell a real
   drop from noise.
4. Recognise shortcut learning, and run and interpret an ablation that tests what a camera contributes.

## The lesson

Read it on the docs site (Projects › P4) or here:

1. [From state to pixels](lesson/01-from-state-to-pixels.md)
2. [How a policy sees](lesson/02-how-a-policy-sees.md)
3. [Augmentation](lesson/03-augmentation.md)
4. [Train on a free GPU](lesson/04-train-on-a-gpu.md)
5. [Shortcuts and robustness](lesson/05-shortcuts-and-robustness.md)
6. [Grade and hand in](lesson/06-grade-and-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

| What | Where | Graded at |
| --- | --- | --- |
| `act_vision`: ACT from front + wrist + joint state | `outputs/act_vision/` | Pass, Merit |
| `act_front_only`: the same recipe without the wrist camera | `outputs/act_front_only/` | Distinction |
| Robustness profile and ablation | the report card of `benchtop grade .` | Merit, Distinction |
| Predictions and the ablation analysis | `reflections.md` | Merit, Distinction |

The success bars (nominal lower bound ≥ 60&nbsp;%; mean lower bound ≥ 40&nbsp;% across the three
perturbation suites) are **provisional** until a reference run on a T4 is measured (ADR-051). The ablation counts only
for two different checkpoints, the second fed no wrist camera (ADR-066).

**What has been run, honestly.** The GPU recipe has been run only at its dry-run size (two training steps
per policy, one graded episode per suite), as a test of the commands, the wrist ablation and the hand-in;
the full T4 training has **not** been done. The reference solution's reflections and its ablation are graded
as met, and its success bars are measured honestly as not met at that size; no trained P4 pair has been
graded and no level is claimed for one, so Distinction for the solution is **unverified** until a trained
pair is recorded in `reference/` (ADR-066).

## Files

| Path | What it is |
| --- | --- |
| `rubric.yaml` | The exam: four suites of 100 exam seeds, two policies, the criteria |
| `practice.yaml` | Practice on 30 validation seeds per suite, plus `textures` |
| `act_size.py` | Chapter 2: builds ACT for two cameras and counts its parameters and tokens |
| `starter/` | Your files: `see_by_hand.py` (chapter 4, five TODOs) and the `reflections.md` template |
| `solution/` | The reference solution of `see_by_hand.py` and a worked-example `reflections.md` (no trained pair has been graded yet, so its success counts are illustrative) |
| `lesson/` | The chapters, with figures made by `tools/p4_lesson_figures.py` |
| `reference/` | Recorded outputs of every command the lesson quotes, and the pixel-change measurements |
| `tests/` | Checks that the lesson, rubric, recorded outputs, starter and solution agree; `P4_CHECK=starter uv run pytest tests/test_p4_see.py -q` checks your TODOs |

The training notebook is `notebooks/p4_act_vision.ipynb` at the repository root. Lesson text is CC BY 4.0;
code is Apache-2.0.
