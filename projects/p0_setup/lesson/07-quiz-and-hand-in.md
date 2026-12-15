---
title: "P0 · 7. Quiz and hand-in"
description: The ten-question tour quiz, the two written reflections, and the files that make up the P0 hand-in, with how each is graded.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 7 of 7
{ .eyebrow }

# Quiz and hand-in

Ten questions check that the tour stuck, and two short pieces of writing show that you can explain what you
saw. Everything goes into `outputs/` and `reflections.md` in the project folder.
{ .lead }

## The tour quiz

Each question has one right answer. The chapter it comes from is named after it; if you are unsure, go back
and rerun the step rather than guessing.

<!-- benchtop:quiz projects/p0_setup/quiz.yaml -->

Write your answers into `outputs/quiz.json`, one lowercase letter per question id. The starter has every id
with a blank answer:

```bash
cp starter/quiz.json outputs/quiz.json
```

```json
{
  "q01": "",
  "q02": "",
  "q03": "",
  "q04": "",
  "q05": "",
  "q06": "",
  "q07": "",
  "q08": "",
  "q09": "",
  "q10": ""
}
```

Fill in each blank with one letter, `"b"` say. A blank, a letter the question does not offer or two letters
at once count as wrong. Pass needs 8 right (80&nbsp;%); Distinction needs all 10. The
key, with an explanation for every answer, is in
[`quiz-key.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p0_setup/quiz-key.yaml).
Read it after you have answered: Benchtop Lab runs on the honour system, and the explanations teach more than
the letters. (Instructors who want to grade the quiz blind hand out the repository without `quiz-key.yaml`
and without `solution/`, whose `quiz.json` holds the answers too, and grade with their own copy of the key.
Learners then see `quiz_score` as not measured when they run `benchtop grade` themselves.)

## The reflections

Write `reflections.md` in the project folder with one section per reflection, headed by its id. The starter
has both headings, with each prompt in a comment (`<!-- … -->`) that the grader ignores:

```bash
cp starter/reflections.md reflections.md
```

```markdown
## replay

…at least 60 words…

## contract

…at least 150 words…
```

`replay` (Merit)
:   You replayed episode 0 of your dataset on LeRobot's simulated robot. Did the gripper reach the red target?
    Say what you predicted, what happened, and why the recorded actions alone could not guarantee the same
    outcome.

`contract` (Distinction)
:   Follow one frame of your dataset from the simulator to the file and back: name what is in
    `observation.state`, `action` and the two camera features, with their units, shapes and types, and explain
    which of them a real SO-101 follower would produce in exactly the same form and which would differ.

Write in your own words and quote your own numbers: your `replay.log`, your episode lengths, your dataset's
statistics. A word count is only the minimum; a reader should be able to check every claim against your files.

## What you hand in

```text
projects/p0_setup/
  outputs/doctor.json        # chapter 1: benchtop doctor --json
  outputs/reach-teleop/      # chapter 4: five episodes of reach
  outputs/replay.log         # chapter 6: lerobot-replay's log
  outputs/quiz.json          # this chapter
  reflections.md             # this chapter
```

| Grade | Criterion | Threshold | Read from |
| --- | --- | --- | --- |
| Pass | Required `benchtop doctor` checks that failed | 0 | `outputs/doctor.json` |
| | Episodes in your dataset | ≥ 5 | `outputs/reach-teleop/` |
| | Error-level findings of `benchtop data check` | 0 | `outputs/reach-teleop/` |
| | Tour quiz | ≥ 80&nbsp;% | `outputs/quiz.json` |
| | The doctor report and the dataset are present | | `outputs/` |
| Merit | Pass, plus LeRobot's replay log | present | `outputs/replay.log` |
| | Actions the replay sent, from the log's cadence summary | ≥ 1 | `outputs/replay.log` |
| | Reflection `replay` | ≥ 60&nbsp;words | `reflections.md` |
| Distinction | Merit, plus the tour quiz | 100&nbsp;% | `outputs/quiz.json` |
| | `benchtop data check` score | ≥ 90 / 100 | `outputs/reach-teleop/` |
| | Episodes you drove with the keyboard or a gamepad | ≥ 5 | `meta/benchtop/recording.json` in the dataset |
| | Reflection `contract` | ≥ 150&nbsp;words | `reflections.md` |

The rubric behind this table is
[`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p0_setup/rubric.yaml).
P0 grades no policy, so it has no exam episodes and no confidence intervals: every criterion is a count, a
score or a file.

## Grade your hand-in

!!! question "Predict"

    The outputs in these chapters come from the key-script recording of chapter 4, with every quiz answer
    right and both reflections written. Which grade will that hand-in earn?

**Run.** From the project folder:

```bash
uv run benchtop grade .
```

`benchtop grade` measures every check from your files (it runs the dataset doctor on your dataset, reads the
recording log, scores `outputs/quiz.json` against the key, and reads the cadence summary at the end of
`outputs/replay.log`), saves those numbers as `checks.json` in the run folder, and grades them. A
`checks.json` of your own is not read. On the reference hand-in it printed:

<!-- benchtop:output reference/grade.txt -->
```text
Grading p0_setup · Setup and tour
hand-in     .
run folder  outputs/benchtop/grade/p0_setup

Measured from your hand-in
Check               Value   From
────────────────────────────────────────────────────────────────────────────────
doctor_failures         0   0 of 6 required checks failed in outputs/doctor.json
dataset_episodes        5   5 episodes in outputs/reach-teleop
dataset_by_hand         0   0 of 5 episodes by hand (5 script)
dataset_errors          0   0 error-level findings
dataset_score      97/100   benchtop data check scored 97/100
quiz_score          100 %   10 of 10 right
replay_steps           92   92 actions sent, from the cadence summary

Criteria
Level         Criterion                 Status      Detail
─────────────────────────────────────────────────────────────────────────────────────────────────
Pass          check doctor_failures     ✓ met       0 ≤ 0
Pass          check dataset_episodes    ✓ met       5 ≥ 5
Pass          check dataset_errors      ✓ met       0 ≤ 0
Pass          check quiz_score          ✓ met       100 % ≥ 80 %
Pass          artifact doctor_report    ✓ met       found outputs/doctor.json
Pass          artifact teleop_dataset   ✓ met       found outputs/reach-teleop
Merit         artifact replay_log       ✓ met       found outputs/replay.log
Merit         check replay_steps        ✓ met       92 ≥ 1
Merit         reflection replay         ✓ met       111 words ≥ 60
Distinction   check quiz_score          ✓ met       100 % ≥ 100 %
Distinction   check dataset_score       ✓ met       97/100 ≥ 90/100
Distinction   check dataset_by_hand     ✕ not met   0 not ≥ 5: 0 of 5 episodes by hand (5 script)
Distinction   reflection contract       ✓ met       246 words ≥ 150

Grade: ✓ Merit
Results: outputs/benchtop/grade/p0_setup/results.json
Report:  outputs/benchtop/grade/p0_setup/report.html
Verify:  benchtop grade . --verify outputs/benchtop/grade/p0_setup/results.json
```

`report.html` is the report card, the same kind every later project produces; open it in a browser. This
output, its `results.json` and `checks.json` are kept in the project's
[`reference/`](https://github.com/StardustModulator/benchtop-lab/tree/main/projects/p0_setup/reference)
folder.

**Explain.** Merit, not Distinction: everything is met except `dataset_by_hand`, because a program typed the
key script, and the recording log says so (`5 script`). A criterion that is not met says why in its detail,
and a value the checker could not measure (a missing file, say) shows as `none` in the first table, with the
command that makes it.

Distinction asks for five episodes you drove yourself with the keyboard or a gamepad. If your hand-in is the
key-script recording, `benchtop teleop` would resume that folder, find its five episodes and stop at once, so move it
aside first, then record by hand:

```bash
mv outputs/reach-teleop outputs/reach-script
MUJOCO_GL=egl uv run benchtop teleop reach --out outputs/reach-teleop --repo-id local/p0-reach
```

Then rerun `benchtop data check` (chapter 5) and the replay (chapter 6) on the new dataset, and update the
numbers your reflections quote: your episodes, your replay. The grader reads how each episode's keys arrived
from the recording log; it cannot see who pressed them, so this part, like the quiz key, runs on the honour
system. If you cannot use a keyboard or a gamepad, the key script is the right way to do P0, and an
instructor can accept it in place of `dataset_by_hand`.

The `Verify` line re-checks a saved result later: that the rubric has not changed and that the recorded
criteria still give the recorded grade.

## What's next

P1, *Kinematics and a scripted expert*, opens up the solver that `benchtop teleop` used: you will compute
where the gripper is from the six joint angles, then invert it, and write a scripted expert that solves a
task without learning anything.
