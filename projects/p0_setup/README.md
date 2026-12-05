<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P0 · Setup and tour

By the end of this project you will have a working robot-learning stack, five teleoperated demonstrations of
the `reach` task that you recorded yourself, and a clear picture of the numbers that flow between a robot, a
dataset and a policy.

| Budget | |
| --- | --- |
| Time | 2–3&nbsp;hours, of which under 1&nbsp;hour is computing |
| Compute | Any laptop; no GPU |
| Prerequisites | Basic Python and a terminal; no robotics |
| Graded on | `benchtop doctor` passes, a valid 5-episode dataset, tour quiz ≥ 80&nbsp;% |

## Learning objectives

1. Install Benchtop Lab and LeRobot, and verify the install with `benchtop doctor`.
2. Explain the SO-101's six joints, their order, their units and where zero is.
3. Record a five-episode dataset of `reach` by teleoperation, and inspect its episodes, features, statistics
   and videos.
4. Replay a recorded episode on a simulated robot with `lerobot-replay`, and explain why replaying actions
   does not replay the outcome.

## The lesson

Read it on the docs site (Projects › P0) or here:

1. [Install and check your machine](lesson/01-install.md)
2. [Meet the SO-101](lesson/02-meet-the-so101.md)
3. [How LeRobot sees a robot](lesson/03-how-lerobot-sees-a-robot.md)
4. [Record five demonstrations](lesson/04-record-five-demonstrations.md)
5. [Look inside the dataset](lesson/05-look-inside-the-dataset.md)
6. [Replay an episode with LeRobot](lesson/06-replay-an-episode.md)
7. [Quiz and hand-in](lesson/07-quiz-and-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

Work in this folder. What you produce goes to `outputs/`, your written answers to `reflections.md`; git
ignores both. When you are done, `uv run benchtop grade .` measures every check from these files and writes
your report card (chapter 7).

| File | From | Graded for |
| --- | --- | --- |
| `outputs/doctor.json` | `benchtop doctor --json` | Pass |
| `outputs/reach-teleop/` | `benchtop teleop reach` | Pass; its doctor score and five episodes you drove for Distinction |
| `outputs/replay.log` | `lerobot-replay --robot.type=sim` | Merit |
| `outputs/quiz.json` | [`quiz.yaml`](quiz.yaml), from `starter/quiz.json` | Pass (≥ 80&nbsp;%), Distinction (100&nbsp;%) |
| `reflections.md` | sections `replay` and `contract`, from `starter/reflections.md` | Merit, Distinction |

The grade criteria are in [`rubric.yaml`](rubric.yaml). P0 grades no policy (ADR-052), so the rubric has no
exam suites: every criterion is a count, a score, a file or a reflection.

## In this folder

| Path | What it is |
| --- | --- |
| `lesson/` | The chapters (CC BY 4.0), rendered on the docs site |
| `rubric.yaml` | What is graded and the thresholds |
| `quiz.yaml`, `quiz-key.yaml` | The tour quiz and its answers with explanations |
| `starter/` | What you start from: the chapter 5 script with three `TODO`s, a blank quiz, the reflection headings |
| `reference/` | The outputs of the reference run the lesson quotes, each block tested against its file |
| `solution/` | The reference solution: the finished script, the quiz answers and model reflections (the honour system applies: try first) |
| `tests/` | Checks that the rubric, quiz, lesson, starter, solution and recorded outputs stay consistent, and an end-to-end run that records five episodes through the keyboard path, hands in the solution and must earn Distinction |
