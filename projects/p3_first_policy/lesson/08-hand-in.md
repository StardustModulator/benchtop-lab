---
title: "P3 · 8. Hand-in"
description: The files that make up the P3 hand-in, the three written reflections, and the one benchtop grade command that grades both policies and the scaling experiment.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 8 of 8
{ .eyebrow }

# Hand-in

You hand in two trained policies, the scaling experiment and three pieces of writing. One `benchtop grade`
run grades all of it and writes the report card.
{ .lead }

## What goes where

Everything lives in the project folder; git ignores `outputs/` and `reflections.md`.

| File | From | Graded for |
| --- | --- | --- |
| `outputs/train/mlp/checkpoints/last/pretrained_model` | chapter 2 | Pass (the better of the two), Merit (the comparison) |
| `outputs/train/act/checkpoints/last/pretrained_model` | chapter 5 | Pass (the better of the two), Merit (the comparison) |
| `outputs/scaling.json` | chapter 7, written by the scaling script | Merit (`scaling_sizes`, `scaling_predicted`) |
| `outputs/scaling.svg` | chapter 7, written by the scaling script | Merit |
| `outputs/scaling/` | chapter 7: each size's demonstrations, checkpoint and practice grade | Merit (the evidence behind `scaling.json`) |
| `reflections.md` | sections `exam_comparison`, `scaling_prediction` and `scaling_explanation` | Merit, Distinction |

The grader *measures* the two scaling checks from these files rather than taking your word for them:
`scaling_sizes` counts the sizes in `outputs/scaling.json` whose practice grade in `outputs/scaling/` really
graded that size's checkpoint, trained with chapter 2's recipe (`benchtop_mlp`, 20,000 steps in batches of
256) on a dataset of that many demonstrations; `scaling_predicted` counts
those whose prediction was in `reflections.md` before the grade ran and still says the same number. So keep
`outputs/scaling/` until you have graded, and do not edit the numbers in `scaling.json` by hand: a number
that the files do not bear out counts for nothing.

## The reflections

Write `reflections.md` in the project folder with one section per reflection, headed by its id. If you did
not copy the template in chapter 7, start from it now (`cp starter/reflections.md reflections.md`). Write
`scaling_prediction` *before* the scaling runs (chapter 7) and leave it as it was.

```markdown
## exam_comparison

…at least 80 words…

## scaling_prediction

…at least 40 words, written before the runs…

## scaling_explanation

…at least 200 words…
```

### `exam_comparison` (Merit, at least 80 words)

> Compare your two policies on the exam: their successes and 95% intervals, whether the interval of their
> difference excludes zero, and where their stage funnels and failure categories differ. Name one cause in
> the training setup (the data, the chunking or the input normalization) that could explain the difference,
> and say how you would test it.

### `scaling_prediction` (Merit, at least 40 words)

> Before you train on 25, 50 and 100 demonstrations, predict the MLP's practice success (out of 30) at each
> size and say why. Write this section first, and do not edit it after the runs: your report card shows it
> next to what happened.

### `scaling_explanation` (Distinction, at least 200 words)

> Explain your scaling result. Compare it with your prediction, say which differences between sizes the 95%
> intervals can and cannot support, and relate what you see to compounding error and covariate shift: would
> more clean demonstrations, noise-injected demonstrations or a different policy help most, and what
> experiment would show it?

A good explanation uses numbers from your own report cards and says how sure each claim is. It does not need
to be long; 200 words is the minimum, not the target.

## Grade it

The official grade runs every suite: the 100 exam seeds that decide Pass and the 30 practice seeds, for both
policies, then reads the scaling files and your reflections.

```bash
MUJOCO_GL=egl uv run benchtop grade . \
  --policy mlp=outputs/train/mlp/checkpoints/last/pretrained_model \
  --policy act=outputs/train/act/checkpoints/last/pretrained_model
```

The first policy named is the primary one (the report leads with it); both are graded on the same seeds, which the comparison needs.
`MUJOCO_GL=egl` lets the grader film failures for the report without a display (on a Mac, leave it out).

!!! info "Filming is the slow part"

    To film failures the grader renders every frame of every episode, because it cannot know in advance
    which ones will fail. On the reference machine, with no GPU and other jobs running, that went at about
    two episodes a minute, so this run's 260 episodes can take two and a quarter hours: start it and leave
    it. If you cannot wait, add `--no-videos`. The grade is exactly the same (chapter 6's took
    1½&nbsp;minutes); only the report card's failure videos are missing.

The report card is `outputs/benchtop/grade/p3_first_policy/report.html`; open it in a browser.

!!! warning "Do not tune on the exam"

    The exam seeds are what make the grade honest. If you change your recipe after seeing exam results and
    re-train until one run gets lucky, the lower bound no longer means what it says. Tune on
    `--suites practice`. Grading the *same* checkpoints again, as here after chapter 6, is fine: the episodes
    are seeded, so the exam result does not change; the run only adds your scaling files and reflections.

!!! info "For instructors: marking the explanation"

    The grader checks only that `scaling_explanation` has 200 words. A strong answer (1) states the measured
    successes with intervals and compares them with the saved predictions, (2) says which differences the
    intervals resolve and which they do not, (3) connects the curve to compounding error and covariate shift
    (chapter 4), and (4) proposes a concrete next experiment with the number of episodes it needs.

    `scaling_predicted` counts the sizes whose prediction was in `reflections.md` when the scaling script
    started that size's grade, and still says the same number at hand-in. It shows the learner followed the
    order, not that the prediction was written blind: the file is the learner's own, and nothing stops
    someone from editing it after seeing a result, or from deleting a grade and running it again. Read the
    predictions next to the results; implausibly exact predictions are worth a conversation.

## Grades at a glance

| Grade | You need |
| --- | --- |
| Pass | The better policy's lower bound ≥ 0.30 on the 100 exam seeds (39 successes) |
| Merit | Pass, both policies compared on the same seeds, the `exam_comparison` reflection, the scaling files with 3 or more sizes predicted in advance, the `scaling_prediction` reflection |
| Distinction | Merit and the `scaling_explanation` reflection |

The thresholds and the measured runs behind them are explained on the
[project page](index.md#how-p3-is-graded).
