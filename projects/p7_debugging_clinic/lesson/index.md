---
title: "P7 · Debugging clinic"
description: Diagnose six broken robot-learning setups without being told what is wrong, using the dataset doctor, probes of your own and a method that tests the cheapest explanation first; then fix each one and write down the evidence.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P7 · Laptop path
{ .eyebrow }

# Debugging clinic

Most robot-learning projects that fail do not fail because of the model. A joint was recalibrated between
recording and deployment, the statistics were computed before the units changed, the actions were logged a
few frames late. In this project you get six such cases, each with one mistake planted in it, and nobody
tells you which. You find each one from evidence, say how you know, and fix it.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>6–10&nbsp;hours of your attention (estimate, provisional); generating your cases takes about 2&nbsp;minutes on a laptop CPU. Merit adds training a policy on at least 4 fixed cases, about 35&nbsp;minutes each on an 8-core CPU if P3's time carries over (provisional, not yet measured on the clinic)</dd>
<dt>Compute</dt><dd>Any laptop; no GPU. An optional vision case films a camera (about 37&nbsp;s an episode without a GPU, so about 31&nbsp;minutes for 50, measured in S55); training a policy on a fixed vision case for Merit needs P4's GPU notebook</dd>
<dt>Prerequisites</dt><dd>P0 (the dataset and the doctor) and P3 (training and grading a policy); P2, P4 and P5 help but are not needed</dd>
<dt>You hand in</dt><dd>outputs/diagnoses.yaml · reflections.md · for Merit, each fixed case's outputs/fixes/case-N/deployment.json · for Distinction, a new case as a patch</dd>
<dt>Graded on</dt><dd>Correct diagnoses with evidence; fixes that restore success; a case of your own</dd>
</dl>

## What you will be able to do

1. **Diagnose** a broken dataset or deployment from evidence: name the fault and the observation that pins it.
2. **Use** the dataset doctor as a first pass, and **explain** what each of its warnings means for a policy.
3. **Measure** what the doctor cannot see (frame timing, joint speeds, how the cube is grasped, what an input
   follows) by running and extending small probes and comparing cases with each other.
4. **Fix** a fault at its source and **verify** the fix: first that the symptom is gone, then that success
   comes back.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Your six cases](01-your-six-cases.md) | six case folders in `outputs/cases/` and an empty diagnosis sheet |
| 2 | [Start with the doctor](02-start-with-the-doctor.md) | the doctor's report on every case, and your first leads |
| 3 | [When the doctor is silent](03-when-the-doctor-is-silent.md) | a probe table of your six cases, and a diagnosis for each |
| 4 | [Fix and verify](04-fix-and-verify.md) | a fix for each case, checked by the evidence that found it |
| 5 | [Write up and hand in](05-write-up-and-hand-in.md) | the filled sheet, `reflections.md` and your report card |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p7_debugging_clinic/` in your copy of
the repository, and writes into its `outputs/` folder; your written answers go in `reflections.md` beside it.
Git ignores both.

```bash
cd projects/p7_debugging_clinic
mkdir -p outputs
```

## Your seed

Your cases come from one whole number, your **seed**. In a class, your instructor gives each learner a
different seed. Studying on your own, pick any number you like **except 0**: seed 0 is this lesson's worked
example, and the chapters show its answers. The same seed always gives the same six cases, so you can delete
your cases and generate them again at any time.

## How P7 is graded

P7 grades your diagnosis sheet, not a policy: `benchtop grade .` reads `outputs/diagnoses.yaml`, works out
your answer key from your seed, and counts. It never tells you *which* diagnoses are wrong, only how many:
you find a wrong one from your evidence, not from the grader. Grades are cumulative: Merit needs Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | At least 5 of your 6 diagnoses right (multiple choice) | `benchtop grade`, from `outputs/diagnoses.yaml` |
| | Evidence of at least 30&nbsp;words for each of the 6 | the same sheet |
| Merit | Pass, plus fixes that bring success back to within 10 percentage points of the clean baseline for at least 4 cases (provisional, see below) | your deployment records and the clean baselines' (`benchtop clinic deploy`) |
| | At least 4 fixes described in 20&nbsp;words or more | the same sheet |
| | How you cracked your hardest case (≥ 150&nbsp;words) | `reflections.md`, section `method` |
| Distinction | Merit, plus a new clinic case of your own, as a patch | `outputs/new-case.patch` |
| | What it plants, how to find and fix it (≥ 200&nbsp;words) | `reflections.md`, section `new_case` |

!!! warning "Merit's bar is provisional"

    "Within 10 points of the clean baseline" needs a policy trained on each case after your fix, deployed the
    way the case says with `benchtop clinic deploy` (chapter&nbsp;4), and a clean baseline from your
    instructor. The 10-point bar has not yet been measured on a policy trained on the clinic's cases, so it is
    *provisional*: PLAN's value, not a calibrated one.

## Further reading

- The [dataset doctor reference](../../reference/dataset-doctor.md): every check, what it measures and its
  thresholds.
- The [debugging clinic reference](../../reference/clinic.md): what a case folder holds, and the
  [diagnosis sheet's format](../../reference/clinic.md#the-diagnosis-sheet).
- Andrej Karpathy, [A recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/)
  (2019): "become one with the data" before you train, the habit this project builds.
