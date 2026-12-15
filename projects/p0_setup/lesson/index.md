---
title: "P0 · Setup and tour"
description: Install Benchtop Lab, meet the SO-101's six joints and their units, record five teleoperated demonstrations in simulation, look inside a LeRobotDataset v3 and replay an episode with LeRobot's own command.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P0 · Laptop path
{ .eyebrow }

# Setup and tour

By the end of this project you will have a working robot-learning stack on your own computer, five
demonstrations you recorded yourself, and a clear picture of the numbers that flow between a robot, a dataset
and a policy (the program that chooses the robot's actions).
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>2–3&nbsp;hours, of which under 1&nbsp;hour is computing</dd>
<dt>Compute</dt><dd>Any laptop; no GPU</dd>
<dt>Prerequisites</dt><dd>Basic Python and a terminal; no robotics</dd>
<dt>You hand in</dt><dd><code>outputs/doctor.json</code> · <code>outputs/reach-teleop/</code> · <code>outputs/replay.log</code> · <code>outputs/quiz.json</code> · <code>reflections.md</code></dd>
<dt>Graded on</dt><dd>Doctor passes, a valid 5-episode dataset, tour quiz ≥ 80&nbsp;%</dd>
</dl>

## What you will be able to do

1. **Install** Benchtop Lab and LeRobot, and **verify** the install with `benchtop doctor`.
2. **Explain** the SO-101's six joints, their order, their units and where zero is.
3. **Record** a five-episode dataset of the `reach` task by teleoperation (driving the arm yourself, live), and **inspect** its episodes,
   features, statistics and videos.
4. **Replay** a recorded episode on a simulated robot with LeRobot's own `lerobot-replay` command, and
   **explain** why replaying actions does not replay the outcome.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Install and check your machine](01-install.md) | `outputs/doctor.json` |
| 2 | [Meet the SO-101](02-meet-the-so101.md) | quiz answers 1–4 |
| 3 | [How LeRobot sees a robot](03-how-lerobot-sees-a-robot.md) | an exported `reach` task |
| 4 | [Record five demonstrations](04-record-five-demonstrations.md) | `outputs/reach-teleop/` |
| 5 | [Look inside the dataset](05-look-inside-the-dataset.md) | the dataset doctor's verdict |
| 6 | [Replay an episode with LeRobot](06-replay-an-episode.md) | `outputs/replay.log` |
| 7 | [Quiz and hand-in](07-quiz-and-hand-in.md) | `outputs/quiz.json`, `reflections.md` |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p0_setup/` in your copy of the
repository, and writes into its `outputs/` folder; your written answers go in `reflections.md` beside it. Those are
your hand-in: the grader reads them, and git ignores both, so nothing you record or write is committed by
accident.

```bash
cd projects/p0_setup
mkdir -p outputs
```

Two folders beside the lesson help: `starter/` holds what you start from (the chapter 5 script with three
`TODO`s, a blank quiz and the reflection headings), and `solution/` holds a finished version of each. The
honour system applies: try first, and open `solution/` to check your work or when you are stuck.

## How P0 is graded

P0 grades no policy: there is nothing to train yet. It checks that your machine works, that your dataset is
well formed, and that you can read the numbers in it. Grades are cumulative: Merit needs Pass, Distinction
needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | No required doctor check failed | `outputs/doctor.json` |
| | At least 5&nbsp;episodes in your dataset, with no error-level findings | `benchtop data check` |
| | Quiz score ≥ 80&nbsp;% (8 of 10) | `outputs/quiz.json` |
| Merit | Pass, plus LeRobot's replay log, showing the actions it sent | `outputs/replay.log` |
| | A reflection on the replay (≥ 60&nbsp;words) | `reflections.md`, section `replay` |
| Distinction | Merit, plus a quiz score of 100&nbsp;% | `outputs/quiz.json` |
| | A dataset doctor score ≥ 90 / 100 | `benchtop data check` |
| | All 5 episodes driven by you (keyboard or gamepad), not a key script | the dataset's recording log |
| | A reflection tracing one frame through the data contract (≥ 150&nbsp;words) | `reflections.md`, section `contract` |

The exact rules are in [`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p0_setup/rubric.yaml).
These thresholds are not provisional: none depends on a trained policy.

## Further reading

- [SO-101 conventions](../../start/conventions.md), the one-page reference for joints, units and observations.
- [The observation–action contract](../../concepts/observation-action-contract.md) and
  [LeRobotDataset v3](../../concepts/lerobot-dataset.md), the two concept primers this project uses.
- The [Hugging Face Robotics Course](https://huggingface.co/learn/robotics-course/unit0/1), unit 1, for the wider
  picture of robot learning.
- The [LeRobot documentation](https://huggingface.co/docs/lerobot), for the commands you meet here.
