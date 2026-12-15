<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P7 · Debugging clinic

By the end of this project you will have diagnosed six broken robot-learning setups without being told what
was wrong, with the evidence for each, and fixed them at their source.

| Budget | |
| --- | --- |
| Time | 6–10&nbsp;hours of your attention (estimate, provisional); generating your six cases takes about 2&nbsp;minutes; Merit adds a CPU training of about 35&nbsp;minutes on each of at least 4 fixed cases (provisional) |
| Compute | Any laptop; no GPU (an optional vision case films a camera; its Merit training needs P4's GPU notebook) |
| Prerequisites | P0 and P3 (P2, P4 and P5 help) |
| Graded on | ≥ 5 of 6 correct diagnoses with evidence (Pass); fixes that restore success (Merit, provisional); a new case of your own (Distinction) |

## Learning objectives

1. Diagnose a broken dataset or deployment from evidence: name the fault and the observation that pins it.
2. Use the dataset doctor as a first pass, and explain what each of its warnings means for a policy.
3. Measure what the doctor cannot see by running and extending small probes and comparing cases with each other.
4. Fix a fault at its source and verify the fix: first that the symptom is gone, then that success comes back.

## The lesson

Read it on the docs site (Projects › P7) or here:

1. [Your six cases](lesson/01-your-six-cases.md)
2. [Start with the doctor](lesson/02-start-with-the-doctor.md)
3. [When the doctor is silent](lesson/03-when-the-doctor-is-silent.md)
4. [Fix and verify](lesson/04-fix-and-verify.md)
5. [Write up and hand in](lesson/05-write-up-and-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

Work in this folder. Your cases and answers go to `outputs/`, your written answers to `reflections.md`; git
ignores both. `uv run benchtop grade .` marks your sheet and writes your report card (chapter 5).

| File | From | Graded for |
| --- | --- | --- |
| `outputs/diagnoses.yaml` | `benchtop clinic sheet`, filled in by you | Pass (diagnoses and evidence); Merit (fixes) |
| `reflections.md`, `## method` | you | Merit |
| `outputs/fixes/case-N/deployment.json` | `benchtop clinic deploy` of your fixed policy | Merit (restored success) |
| `outputs/new-case.patch` and `reflections.md`, `## new_case` | `git format-patch` of your new clinic case | Distinction |

Restored success (Merit) is measured from deployment records: `benchtop clinic deploy` runs your fixed policy
the way its case says, and the grade compares it with the clean baseline your instructor deploys the same way
(`outputs/clean/`). The 10-point bar is provisional (see the lesson's index).

## What is here

| Path | What |
| --- | --- |
| `rubric.yaml` | what `benchtop grade` checks, with PLAN §5.3's bars (ADR-059) |
| `lesson/` | the chapters; `lesson/code/probes.py` is chapter 3's probe table |
| `reference/` | every command output the lesson quotes, recorded on the worked example (seed 0), and its graded sheet |
| `starter/` | `fix_case.py` with six numpy TODOs (chapter 4) and the `reflections.md` template |
| `solution/` | the reference `fix_case.py`, worked reflections and a model contributed case, `new-case.patch` |
| `tests/` | the rubric, the probes, the fixes (`P7_CHECK=starter` checks yours), the lesson and an end-to-end grade |
