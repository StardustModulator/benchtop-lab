---
title: "P8 · 5. Deploy with lerobot-rollout"
description: Run your trained policy on the real follower with LeRobot's lerobot-rollout, one supervised, speed-limited trial at a time, and decide the settings you will keep for all twenty trials of the evaluation.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Chapter 5
{ .eyebrow }

# Deploy with lerobot-rollout

Until now a person moved the arm. In this chapter a network you trained does, at 30 decisions a second,
with nobody's hand on the leader. Go slowly: one trial, speed-limited, your hand by the power plug, and only
then the settings you will evaluate with.
{ .lead }

## Before the first run

Follow the [order in which to trust a policy](../../guides/real-arm-safety.md#the-order-in-which-to-trust-a-policy):

1. **Simulation first.** A policy trained on real images cannot be graded in simulation, so your twin's
   grade on 100 exam seeds (chapter 4) stands in for it: same recipe, same task. If that recipe cannot do
   the task in simulation, the real one is unlikely to, and the real arm is the wrong place to find
   out why. Look at the twin's failures in its report first.
2. **Calibration.** Run chapter 1's check again if anything has been knocked, moved or recalibrated since.
   The policy only knows the calibration its demonstrations were recorded with.
3. **A clear table.** Only the mat, the box and the cube. No camera, cable or hand within the arm's reach.
4. **The plug.** Can you reach the follower's power plug without leaning over the arm? Pulling it is the
   emergency stop; Ctrl-C is not.

## Read the command before you run it

`lerobot-rollout` is LeRobot's single command for running a trained policy on a robot. It has several
*strategies*; you need only one.

!!! question "Predict"

    You want to run the policy for one trial of at most 60&nbsp;s, with nothing recorded, and have the arm go
    back to where it started. Which strategy would you choose, which option limits the time, and what does
    that option do if you leave it out?

**Run.** Read the options (this reads nothing and moves nothing):

```bash
uv run lerobot-rollout --help
```

The lines that answer the question (LeRobot 0.7.0):

```text
--8<-- "projects/p8_real_arm/reference/rollout-help.txt"
```

**Explain.** `base` runs the policy autonomously and records nothing (`episodic` records a dataset with
reset phases, `dagger` lets you take over with the leader; neither is needed here). `--duration` defaults to
0, which means *run until stopped*: always pass `--duration=60`, the evaluation's time limit for a trial. And
because `--return_to_initial_position` is on by default, the arm glides back to the pose it started in when
the time is up, then LeRobot turns the torque off. The folded start pose hangs above the table, held only by
the motors, so **the arm sags or drops when the torque goes**: at the end of every run, support the upper arm
with your hand (from the side, never between the links), or have the cube, the box and your fingers well
clear of where it falls.

## The first, slow trial

**Needs your arm.** Put the cube on the `B2` cross (the middle of the mat, inside the simulator's training
region), fold the follower, put your hand by the plug, and run:

```bash
uv run lerobot-rollout --strategy.type=base \
  --policy.path=outputs/train/real-act/checkpoints/last/pretrained_model \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30} }" \
  --robot.max_relative_target=3 \
  "--task=Put the red cube in the box." --duration=60 --play_sounds=false
```

The camera names, indexes and sizes must be exactly those you recorded with: the policy looks for `front` and
`wrist` images of the size it was trained on. `--robot.max_relative_target=3` clips every new target to
within 3° of where the joint is now, so no joint moves faster than about 90° a second (see [Torque and
speed](../../guides/real-arm-safety.md#torque-and-speed)). Add `--device=cuda` (NVIDIA) or `--device=mps`
(Apple) if your laptop has a GPU. ACT predicts a whole 50-step chunk at a time, so a laptop CPU may keep up,
but nobody has measured it with two 640 × 480 cameras (*provisional*): if the arm pauses briefly about every
1.7&nbsp;s (each new chunk), the CPU is too slow, and a GPU or Apple's `mps` fixes it.

Pull the plug at once if the arm heads for anything that is not the cube or the box: the edge of the table,
a camera, its own base. Then write down what it did; that is information, not a failure of yours.

## When a trial has succeeded

`lerobot-rollout` does not know the task: it runs the policy for the whole 60&nbsp;s, even after the cube is in
the box. **Judge the outcome when the run's time is up, before the arm glides back**: success means the whole
cube inside the box, at rest, and let go, as in simulation. A cube the policy put in and then pulled out again
is a failure at that moment; so is one still pinched by the jaws. Write down the moment you judge at, and
judge every trial the same way.

## Decide the evaluation settings

After a slow trial that did nothing unsafe, choose the settings for the evaluation and **keep them for all
twenty trials**. A number measured with three settings is not one number.

- **Speed.** Keep `--robot.max_relative_target=3` if the policy needs it to behave; remove it if the slow
  trial was safe and you want the speed it was trained at. Clipped motion is slower than the demonstrations,
  which can itself change what the policy does.
- **Time limit.** `--duration=60`, the logger's default. If the task needs longer, pass the same number to
  `--duration` and to `benchtop real eval --time-limit`, so the log states the limit the arm really had.
- **Reset.** The five steps the logger prints before every trial, the same every time.

Write the settings down; they go in the notes of chapter 6 and in your reflections.

## You keep

- One slow, supervised trial on the real arm that did nothing unsafe, and what you saw it do.
- The exact `lerobot-rollout` command you will evaluate with, settings decided.
