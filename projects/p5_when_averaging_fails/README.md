<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P5 · When averaging fails

See why a policy trained by squared error drives the cube into the wall when the demonstrations go around it
both ways; measure mode coverage; and train Diffusion Policy and ACT on the same two-route demonstrations to
find out, on the same exam seeds, which one averages.

| Budget | |
| --- | --- |
| Time | 5–7&nbsp;hours of your attention, plus a day or two of unattended runs (two trainings of about 4&nbsp;hours each and the exam grade; estimates, provisional) |
| Compute | A free GPU notebook (Kaggle or Colab, T4); or a CPU path from object poses (untimed; graded the same way) |
| Prerequisites | P3 (behaviour cloning, ACT, reading an interval); P4 helps for the GPU notebook |
| Graded on | Diffusion Policy's success, the share of each route, a collision comparison with ACT |

## Learning objectives

1. Explain what a multimodal action distribution is, and why a policy trained with mean squared error
   regresses to the mean of its modes.
2. Measure mode coverage: which route each successful episode took, each route's share with its interval,
   and how often a policy touches the wall.
3. Explain how ACT's latent variable and Diffusion Policy's denoising each deal with more than one right
   answer, and what each costs when the robot acts.
4. Train Diffusion Policy and ACT on the same demonstrations, grade both on the same exam seeds and argue
   from the numbers which one averages.

## The lesson

Read it on the docs site (Projects › P5) or here:

1. [Two ways around the wall](lesson/01-two-ways-around.md)
2. [Regression to the mean](lesson/02-regression-to-the-mean.md)
3. [Measure mode coverage](lesson/03-measure-mode-coverage.md)
4. [Latents and denoising](lesson/04-latents-and-denoising.md)
5. [Train both on a free GPU](lesson/05-train-both.md)
6. [Grade and hand in](lesson/06-grade-and-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

| What | Where | Graded at |
| --- | --- | --- |
| `diffusion`: Diffusion Policy from front + wrist + joint state (or from object poses on the CPU path) | `outputs/diffusion/` | Pass, Merit |
| `act`: ACT trained on the same demonstrations | `outputs/act/` | Distinction |
| Success, route shares and the comparison | the report card of `benchtop grade .` | Pass, Merit, Distinction |
| Predictions and the collision analysis | `reflections.md` | Merit, Distinction |

The bars (Diffusion Policy's lower bound ≥ 60&nbsp;%; each route between 25&nbsp;% and 75&nbsp;% of its
successes) are **provisional** until a reference run on a T4 is measured (ADR-051).

**What has been run, honestly.** The GPU recipe has been run only at its dry-run size (two training steps
per policy, one graded episode), as a test of the commands and the hand-in; the full T4 training has **not**
been done. P5's reference will be a pair trained on the CPU path from object poses, graded with this
rubric, and judged against the bars as measured, met or not; until that run is recorded in `reference/`,
no trained P5 policy has been graded and no level is claimed for one (ADR-064). The CPU pair will be the
shipped reference; the bars stay provisional until the T4 run is measured.

## Files

| Path | What it is |
| --- | --- |
| `rubric.yaml` | The exam: 100 exam seeds of `obstacle_place`, two policies, the criteria |
| `practice.yaml` | Practice on 30 validation seeds, with the exam's Pass and Merit bars |
| `mode_coverage.py` | Reads a `results.json`: success, routes and each route's share, contact with the wall, and the difference between policies |
| `policy_facts.py` | Chapter 4: LeRobot's ACT and Diffusion Policy settings, read from the installed package |
| `starter/` | Chapter 4's `denoise_by_hand.py` with four TODOs, and `reflections.md` with the two headings and their prompts |
| `solution/` | The finished `denoise_by_hand.py` and the instructor's model reflections (the honour system applies) |
| `lesson/code/` | The chapter 2 programs and `blends.py`, the scripted stand-ins graded in chapter 3 |
| `lesson/` | The chapters, with figures made by `tools/p5_lesson_figures.py` |
| `reference/` | Recorded outputs of every command the lesson quotes, and the blend measurements |
| `tests/` | Checks that the lesson, rubric, metric, starter, solution and recorded outputs agree; `P5_CHECK=starter uv run pytest tests/test_p5_denoise.py -q` checks your chapter 4 functions |

The training notebook is `notebooks/p5_diffusion.ipynb` at the repository root: it trains both policies and
packs them into `checkpoints.zip` for `outputs/`. Lesson text is CC BY 4.0;
code is Apache-2.0.
