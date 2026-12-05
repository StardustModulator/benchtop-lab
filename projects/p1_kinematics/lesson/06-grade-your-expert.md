---
title: "P1 · 6. Grade your expert"
description: Run your expert on 100 held-out exam seeds per suite with benchtop grade, read the success rates and their Wilson intervals, and see why the object_mass and friction perturbations decide Merit.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 6 of 7
{ .eyebrow }

# Grade your expert

Your expert picked up the cube on the seeds you tried. That is an anecdote. In this chapter you measure it:
100 episodes per condition, on seeds you have never seen, with an interval that says how much the number
could move with another 100.
{ .lead }

## Exam seeds and suites

A **seed** fixes everything random about an episode: where the cube starts, its angle, the arm's starting
offset. P1's rubric runs four **suites** of 100 episodes each on the **exam** seeds, a set derived from the
project's name that your own experiments never use (the [grading guide](../../guides/grading.md) explains
splits):

| Suite | Condition | Counts for |
| --- | --- | --- |
| `nominal` | the task as you developed it | Pass: lower bound ≥ 0.85 |
| `mass` | `object_mass` at severity 2: the cube 1.5–2× heavier or lighter | Merit: lower bound ≥ 0.70 |
| `friction` | `friction` at severity 2: contacts 1.3–1.6× grippier or 0.63–0.77× as grippy | Merit: lower bound ≥ 0.70 |
| `noise` | `action_noise` at severity 2: every joint target off by 0.5–1° of random noise | nothing; chapter&nbsp;7 |

A **perturbation** changes one thing about the world on purpose, to test whether a policy depends on it.
The [task reference](../../reference/tasks/pick_lift.md) lists `pick_lift`'s.

## How a rate becomes a grade

A success rate from 100 episodes is an estimate. The rubric uses the lower bound of its 95&nbsp;%
[Wilson interval](../../concepts/wilson-interval.md): the smallest true rate that could plausibly have
produced your count. For 100 episodes, a lower bound of 0.85 needs at least 92 successes (91 gives 0.838),
and 0.70 needs at least 79 (78 gives 0.689). So Pass leaves room for eight failures in 100, and Merit for 21.

## Run the grader

Benchtop Lab's built-in `pick_lift` expert is a good yardstick. Grade it with your project's rubric first,
so you know what the output looks like and what a strong expert scores.

!!! question "Predict"

    The built-in expert is planned once from the first observation and then played back step by step. Which
    suites do you expect it to pass? Will the cube's mass matter?

**Run.** From the project folder:

```bash
uv run benchtop grade rubric.yaml -p expert --no-videos --out outputs/reference
```

```text
Grading p1_kinematics · Kinematics and a scripted expert
policy      expert
run folder  outputs/reference
•  nominal  pick_lift  100 episodes  7 workers
…
Suites
Policy   Suite      Successes   Rate   95% interval
───────────────────────────────────────────────────
policy   nominal      100/100   1.00   [0.96, 1.00]
policy   mass         100/100   1.00   [0.96, 1.00]
policy   friction     100/100   1.00   [0.96, 1.00]
policy   noise         84/100   0.84   [0.76, 0.90]

Criteria
Level         Criterion                  Status      Detail
────────────────────────────────────────────────────────────────────────────────
Pass          check fk_max_error_mm      ✕ not met   no value for
                                                     fk_max_error_mm in
                                                     checks.json
…
Pass          success_lb95 on nominal    ✓ met       lower bound of the 95%
                                                     interval of the success
                                                     rate: 0.96 ≥ 0.85 (nominal
                                                     100/100 successes)
Merit         success_lb95 on mass       ✓ met       …
Merit         success_lb95 on friction   ✓ met       …
Distinction   reflection failure_modes   ✕ not met   no answer to failure_modes
                                                     (a ## failure_modes section
                                                     in reflections.md)

Grade: ✕ Fail
Results: outputs/reference/results.json
Report:  outputs/reference/report.html
Verify:  benchtop grade rubric.yaml --verify outputs/reference/results.json
```

**Explain.**

- 100 of 100 on `nominal`, `mass` and `friction`: a top-down pinch of a 20&nbsp;g cube is not sensitive to
  doubling or halving its weight, or to the contact friction at severity 2. The servo's grip force is far
  more than the cube needs. The lower bound of 100/100 is 0.96, not 1: 100 episodes cannot prove perfection.
- The grade is still **Fail**, because the built-in expert is not your work: there is no `checks.json` with
  your kinematics, and no reflection. A rubric grades the whole project, not one number.
- `noise` is the interesting line: 84/100, measured but not graded. Chapter&nbsp;7 is about it.
- Without `--no-videos` the grader also films every failure and a sample of successes for the report card,
  which renders camera images and takes longer; keep `--no-videos` while you iterate and film the final
  run.

## Grade your own expert

Your expert lives in `starter/p1/expert.py`, so tell Python where to find the package `p1` and pass the
class as `module:object`:

```bash
PYTHONPATH=starter uv run benchtop grade rubric.yaml -p p1.expert:PickLiftFSM --out outputs/grade
```

The grader imports your class in each worker process, creates it with no arguments and plays 400 episodes.
An exception inside `act` fails that episode only; the others go on. Then open
`outputs/grade/report.html` in a browser: it has the same tables, a **stage funnel** (how many episodes
reached `reach`, `grasp`, `lift` and `hold`), the **failure categories**
([failure taxonomy](../../concepts/failure-taxonomy.md)) and videos of the failures.

!!! note "Your kinematics in the grade"

    The three `check` criteria read `checks.json`, which the project's checker writes after measuring your
    `fk()` and `ik()` on the protocol of chapters&nbsp;2 and 4. The checker and the one command that runs
    it come with P1's starter code (`starter/`, with its own README); until you have run it, those criteria
    show *no value*, as above.

!!! note "For instructors: what Merit separates"

    The built-in expert scores 100 of 100 under both Merit perturbations, so Merit is not meant to be hard
    for a sound expert: it follows from a Pass expert that grips firmly and lifts gently. It catches the
    fragile ones, such as a grip that only just holds or a lift fast enough to fling the cube. Distinction,
    the analysis of chapter&nbsp;7, is what separates strong work.

## If your expert falls short

Read the funnel before the rate. Episodes that never reach `grasp` point at the approach and the pinch
(height, jaw angle, arriving too fast); episodes that reach `grasp` but not `lift` point at the close (not
waiting for the gripper to settle) or at lifting before the grip is firm. Pick three failed episodes from the
report, watch their videos, and see what happens before you change any number.
[Common failures](common-failures.md) lists the ones seen while writing this lesson.
