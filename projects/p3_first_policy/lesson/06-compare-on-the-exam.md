---
title: "P3 · 6. Compare the two on the exam"
description: Grade the MLP and ACT together on the 100 exam seeds, read the interval of their difference, and see how much a second training run of the same recipe moves the result.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 6 of 8
{ .eyebrow }

# Compare the two on the exam

You have two policies and a practice grade for at least one. Now grade both on the exam, in one run, so that
they face exactly the same 100 starting positions, and let the report card say whether one is really better.
{ .lead }

!!! question "Predict"

    Write down three things before you run the grade: the MLP's exam successes (out of 100), ACT's, and
    whether you expect the report to be able to tell them apart.

## The official grade

```bash
MUJOCO_GL=egl uv run benchtop grade . \
  --policy mlp=outputs/train/mlp/checkpoints/last/pretrained_model \
  --policy act=outputs/train/act/checkpoints/last/pretrained_model --no-videos --workers 3
```

Both policies run every suite: the 100 exam seeds and the 30 practice seeds, 260 episodes. `--no-videos`
skips filming: the grade is exactly the same, and the reference run took 1½&nbsp;minutes. Filming renders
every frame of every episode (the grader cannot know in advance which ones will fail), which on a machine
without a GPU is slow: the same command with videos managed about two episodes a minute on the reference
machine. Chapter 8's hand-in grade films them for the report card. `MUJOCO_GL=egl` only matters when
filming; on macOS, leave it out; on Windows, run every command inside WSL. The output, trimmed:

```text
Grading p3_first_policy · Your first policy
mlp         outputs/train/mlp/checkpoints/last/pretrained_model
act         outputs/train/act/checkpoints/last/pretrained_model
run folder  outputs/benchtop/grade/p3_first_policy
•  nominal  pick_place  100 episodes  3 workers
✓  seed 7946728910241094834  succeeded  stage release  269 steps
✓  seed 5792995598134224133  succeeded  stage release  298 steps
…
•  nominal  pick_place  54/100 succeeded  rate 0.5400  95% Wilson interval [0.4426, 0.6344]
•  practice  pick_place  14/30 succeeded  rate 0.4667  95% Wilson interval [0.3023, 0.6386]
…
•  nominal  pick_place  26/100 succeeded  rate 0.2600  95% Wilson interval [0.1840, 0.3537]
•  practice  pick_place  5/30 succeeded  rate 0.1667  95% Wilson interval [0.0734, 0.3356]

Suites
Policy   Suite      Successes   Rate   95% interval
───────────────────────────────────────────────────
mlp      nominal       54/100   0.54   [0.44, 0.63]
mlp      practice       14/30   0.47   [0.30, 0.64]
act      nominal       26/100   0.26   [0.18, 0.35]
act      practice        5/30   0.17   [0.07, 0.34]

Comparisons
Suite      Difference   A − B     95% interval   Verdict
──────────────────────────────────────────────────────────
nominal    mlp − act    +0.28   [+0.14, +0.40]   ✓ mlp is better
practice   mlp − act    +0.30   [+0.06, +0.50]   ✓ mlp is better
Policies differ only when the interval of the difference excludes zero
(Newcombe, 95%).

Criteria
Level         Criterion                   Status      Detail
Pass          success_lb95 on nominal     ✓ met       max lower bound of the 95% interval of the
              (max of mlp, act)                       success rate over 2 policies (mlp/nominal
                                                      0.44, act/nominal 0.18): 0.44 ≥ 0.30 …
Merit         artifact comparison         ✓ met       mlp and act compared on the same seeds of nominal
Merit         artifact scaling_plot       ✕ not met   outputs/scaling.svg does not exist
…

Grade: ✓ Pass
```

The rest of the Merit rows wait for chapter 7's experiment and your reflections. Every number above is
recorded in [`baselines/calibration/p3-lesson.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-lesson.json)
(`exam_grade`).

??? example "Explain"

    **The MLP: 54 of 100, the same as calibration.** Its checkpoint is the one calibration graded, and every
    episode is seeded, so the exam gives exactly the same result every time. Pass is measured on the better
    policy: its lower bound, 0.44, clears 0.30.

    **ACT: 26 of 100**, half the MLP. The report's stage funnel shows where the difference comes from: both
    policies reach the cube in almost every episode (99 and 97 of 100), but the MLP closes its gripper on
    the cube in 72 episodes and ACT in 31. ACT's failures are 66 `missed_grasp` and not a single `jitter`;
    the MLP's are 19 `missed_grasp` and 14 `jitter`. ACT's chunks commit, so it never shakes between two
    plans, but it closes the gripper in the wrong place.

    A likely reason is in chapter 5's prediction: ACT saw 256,000 training samples, two and a half passes
    over the data, against the MLP's 5.1 million. Its training loss was still falling when it stopped. A
    bigger, more expressive network is not a better policy until it has been trained enough to be precise.
    That is a hypothesis, not a finding: testing it needs a longer ACT run graded on the practice seeds.

## Reading the comparison

Two success rates with overlapping intervals do not, on their own, say whether one policy is better. The
grader computes **Newcombe's interval for the difference** of the two rates (the
[comparison primer](../../concepts/comparing-policies.md)), and the report card's comparison section states
the result in words: it says "`mlp` is better" (or the other way round) only when that interval excludes zero,
and "No detectable difference" otherwise.

On the exam the difference is **+0.28, with a 95% interval of [+0.14, +0.40]**. The interval excludes
zero, so the report says "`mlp` is better": a gap this large would be very unlikely if the
two policies were equally good and only the seeds differed.

!!! question "Predict"

    On the 30 practice seeds the difference is about the same, +0.30. Will its interval be wider or narrower
    than the exam's, and will it still exclude zero?

??? example "Explain"

    Wider: [+0.06, +0.50], because 30 episodes per policy say less than 100. It still just excludes zero
    here, since the gap is large. A gap of 10 points would not be resolved by 30 practice seeds, and often
    not by 100 exam seeds either: that is the [comparison primer](../../concepts/comparing-policies.md)'s
    point about planning the number of episodes before you compare.

## One run is one sample { #one-run-is-one-sample }

The interval on a grade covers the luck of *which seeds* were drawn. It does not cover the luck of *training*:
the initial weights and the order of the batches, both fixed by the training seed. To see how much that
matters, the reference recipe of chapter 2 was trained three times on the same 400 demonstrations, changing
only `--seed`, and each checkpoint was graded on the same 100 exam seeds
([`baselines/calibration/p3-seeds.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-seeds.json)):

| Training seed | Exam successes | 95% interval | `jitter` | `missed_grasp` |
| ---: | ---: | --- | ---: | ---: |
| 1000 (LeRobot's default, the reference run of your recipe) | 54 / 100 | <span class="interval">[0.44, 0.63]</span> | 14 | 19 |
| 2000 | 56 / 100 | <span class="interval">[0.46, 0.65]</span> | 14 | 18 |
| 3000 | 59 / 100 | <span class="interval">[0.49, 0.68]</span> | 13 | 15 |

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p3-exam">
--8<-- "projects/p3_first_policy/lesson/figures/exam.svg"
</div>
<figcaption id="fig-p3-exam">The MLP recipe trained with three seeds, and ACT, on the same 100 exam seeds, with 95% Wilson intervals; the dashed line on each row is the Pass bar, which the <em>lower</em> end of an interval must reach. The three MLP runs differ by less than their intervals; ACT is clearly behind. Data: <code>p3-seeds.json</code> and <code>p3-lesson.json</code> in <code>baselines/calibration/</code>.</figcaption>
</figure>

!!! question "Predict"

    Your classmate trains the same recipe with `--seed=3000` and gets 59 where you got 54. Is their policy
    better?

??? example "Explain"

    Not in any way these numbers can show. Five points is well inside each grade's own interval (about ±10
    points at 100 episodes), and the three runs fail in the same proportions. Two lessons follow. First, a
    difference between two policies has to beat *both* kinds of luck before it means anything: compare
    recipes, not single runs, when you can afford it. Second, the Pass bar was checked against all three
    runs: each clears a lower bound of 0.30 by more than 0.10, so an unlucky training seed does not fail a
    correct recipe.
