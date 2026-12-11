<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P2 · Demonstrations that teach

By the end of this project you will have a 100-episode `pick_place` dataset that passes a quality gate, a
teleoperated dataset you recorded yourself, and the eye to find what is wrong with someone else's data
before a policy learns it.

| Budget | |
| --- | --- |
| Time | 4–6&nbsp;hours, of which under 1&nbsp;hour is computing |
| Compute | Any laptop; no GPU |
| Prerequisites | [P0 · Setup and tour](../p0_setup/README.md); P1 helps but is not required |
| Graded on | Dataset doctor score ≥ 90 with no errors, workspace coverage ≥ 80&nbsp;%, three planted problems found |

## Learning objectives

1. Record demonstrations with a scripted expert and by teleoperation, and explain how the two differ.
2. Read a LeRobotDataset v3 at the level of its files: which rows a policy samples, and from where.
3. Measure a dataset's workspace coverage and its strategy consistency, and explain why a policy that
   averages contradictory demonstrations follows none of them.
4. Trim idle frames and filter failed or odd episodes, and say what each one would cost a policy.
5. Diagnose a dataset with three planted problems using the dataset doctor, and explain each one.

The lesson's index says how each objective is assessed, under "How P2 is graded"; objective 2 is
practised but not graded on its own.

## The lesson

Read it on the docs site (Projects › P2) or here:

1. [Demonstrations from the expert](lesson/01-demonstrations-from-the-expert.md)
2. [Inside a LeRobotDataset](lesson/02-inside-a-lerobotdataset.md)
3. [Demonstrations by hand](lesson/03-demonstrations-by-hand.md)
4. [Coverage and consistency](lesson/04-coverage-and-consistency.md)
5. [Trim and filter](lesson/05-trim-and-filter.md)
6. [What the doctor checks](lesson/06-what-the-doctor-checks.md)
7. [Find the planted problems](lesson/07-find-the-planted-problems.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

Work in this folder. What you produce goes to `outputs/`, your written answers to `reflections.md`; git
ignores both (and the `checks.json` the grader reads).

| File | From | Graded for |
| --- | --- | --- |
| `outputs/pick_place-expert/` | `benchtop demo pick_place --episodes 100` | Pass: 100 episodes, doctor ≥ 90, no errors, coverage ≥ 0.8 |
| `outputs/pick_place-expert-doctor/` | `benchtop data check … --out` | Pass |
| `outputs/diagnosis.yaml` | your diagnosis of the exam dataset (`starter/diagnosis.yaml` is the format) | Pass: 3 of 3 planted problems, none wrong |
| `outputs/pick_place-teleop/` | `benchtop teleop pick_place`, trimmed with `outputs/trim.py` | Merit: 10 successful episodes, no errors; Distinction: doctor ≥ 90, no idle starts (D4) |
| `reflections.md` | sections `consistency` and `costs` | Merit, Distinction |

The grade criteria are in [`rubric.yaml`](rubric.yaml). P2 grades no policy (ADR-052): every criterion is a
count, a score, a file or a reflection. The Pass bars on the expert dataset are calibrated
(`baselines/calibration/thresholds.json`, ADR-047); the rest of P2's grading is ADR-058.

Grade your hand-in from this folder with `uv run benchtop grade .`. P2's checker
(`benchtop_lab.checkers.p2_demonstrations`) measures every check from your files: it runs the dataset
doctor on both datasets itself (the saved report is evidence, not the measurement), reads each dataset's
recording log, and compares `outputs/diagnosis.yaml` with the problems the exam's seed planted.

## In this folder

| Path | What it is |
| --- | --- |
| `lesson/` | The chapters (CC BY 4.0), rendered on the docs site |
| `rubric.yaml` | What is graded and the thresholds |
| `exam.yaml` | The exam's seed: the three planted problems are drawn from it, so no file names them |
| `starter/` | `trim.py` with three TODOs (chapter 5), the diagnosis format, the reflection headings |
| `solution/` | The reference solution: `trim.py`, `diagnose.py` (how the reference reads the exam's report) and the reflections; it names the exam's problems, so try the exam first |
| `reference/runs.json` | The reference runs behind the lesson's numbers, re-recorded by a test |
| `tests/` | Checks that the rubric, the lesson, the starter and the solution stay consistent, and an end-to-end run that earns Distinction |
