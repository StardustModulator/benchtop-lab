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

Write your answers into `outputs/quiz.json`, one lowercase letter per question id:

```json
{
  "q01": "a",
  "q02": "a",
  "q03": "a",
  "q04": "a",
  "q05": "a",
  "q06": "a",
  "q07": "a",
  "q08": "a",
  "q09": "a",
  "q10": "a"
}
```

(Those letters are placeholders, not the answers.) Pass needs 8 right (80&nbsp;%); Distinction needs all 10. The
key, with an explanation for every answer, is in
[`quiz-key.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p0_setup/quiz-key.yaml).
Read it after you have answered: Benchtop Lab runs on the honour system, and the explanations teach more than
the letters. (Instructors who want to grade the quiz blind keep their own copy of the key and hand out the
repository without it.)

## The reflections

Write `reflections.md` in the project folder with one section per reflection, headed by its id:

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
| | Episodes driven by a person (keyboard or gamepad) | ≥ 5 | `meta/benchtop/recording.json` in the dataset |
| | Reflection `contract` | ≥ 150&nbsp;words | `reflections.md` |

The rubric behind this table is
[`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p0_setup/rubric.yaml).
P0 grades no policy, so it has no exam episodes and no confidence intervals: every criterion is a count, a
score or a file.

!!! note "Automatic checking"

    The checker that reads these files and writes the grade, with a report card like every later project's,
    comes with P0's starter code. Until then, `benchtop grade p0` says that it cannot grade P0 yet; check
    your hand-in against the table above.

## What's next

P1, *Kinematics and a scripted expert*, opens up the solver that `benchtop teleop` used: you will compute
where the gripper is from the six joint angles, then invert it, and write a scripted expert that solves a
task without learning anything.
