---
title: Safety with a real arm
description: How to work safely with a real SO-101 — the emergency stop, pinch points, a clear workspace, LeRobot's torque defaults and speed limit, and the order in which to trust a new policy.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Guides · Real SO-101
{ .eyebrow }

# Safety with a real arm

The SO-101 is a small arm, but its motors are strong enough to pinch a finger, knock a mug of coffee into a
laptop or pull a camera off the table, and a policy can send it somewhere you did not expect. Read this page
before the arm moves for the first time, and run the checklist before every session.
{ .lead }

Three terms carry this page:

- The **follower** is the arm that does the work and carries the motors that move under command; the
  **leader** is the arm you move by hand to teleoperate it.
- **Torque** is the turning force a motor applies. A motor with torque **enabled** holds its position and
  pushes back; with torque disabled the joint is limp and moves freely by hand.
- A **policy** is the program that picks the arm's next target from what the cameras and joints report. An
  **untested** policy is one that has not yet succeeded in simulation, or, for a policy trained on real
  images (which simulation cannot grade), one whose recipe has not succeeded on a sim twin's data.

## The emergency stop is the power plug

**Pull the follower's power plug.** The motors lose power and the arm goes limp at once, wherever it is.
Before every session, check that you can reach the plug, or a switched power strip, without leaning over
the arm.

Ctrl-C and the **USB** cable are not emergency stops. Ctrl-C asks the program to stop; LeRobot then
normally turns the torque off, but only if the program still responds and the bus still works. Because
Ctrl-C and the normal end of every LeRobot command turn the torque off, a raised arm drops then too: keep
the area under it clear. Unplugging USB stops new commands, but powered Feetech motors keep holding, and
pushing towards, the last target they were given. Only the power plug always works.

When the power goes, a raised arm drops onto the table. Keep the area under the arm clear, and catch the arm
if you can do so without putting your hand between its links.

## Before you power the arm

- [ ] The follower's base is **clamped** to a stable table. An unclamped arm can tip over when it reaches out.
- [ ] Nothing you care about is **within reach**. The SO-101 reaches up to about 45 cm from its base in every
      direction it can turn to, including behind it and above the table; clear everything within 50 cm except
      the mat, the task's objects and the cameras you placed for it.
- [ ] **Cables** (power, USB, camera) are routed so the arm cannot catch them through its whole range: move
      it by hand, power off, and watch.
- [ ] **You can reach the power plug** (above).
- [ ] **No children or pets** near the table while the arm is powered.
- [ ] The **power supply** is the one meant for your motors. SO-101 kits are built with different motor
      versions, each with its own supply voltage; LeRobot's SO-101 assembly guide says which goes with which.

## Pinch points

Keep your fingers out of these while the arm is powered:

- **The gripper's jaws**: they close with enough force to hold a cube firmly, and a policy may close them at
  any moment. Never put a finger between them to "test" a grasp.
- **Between the links** at the elbow and the wrist: these gaps close completely as the joints fold.
- **The base**, as the shoulder turns: a hand resting on the table next to it can be pushed or trapped
  against an object.

If you must adjust something on the arm, pull the power plug first. To move the follower by hand, it must
be unpowered or have its torque disabled.

## Torque and speed

- **Keep LeRobot's torque and motor-gain defaults.** Do not raise torque limits or position gains to make a
  weak policy "push harder"; that turns a missed grasp into a collision.
- **Limit the speed of anything new.** LeRobot's SO-101 follower takes `--robot.max_relative_target`: each
  new target is clipped to within that many degrees of the joint's *measured* position (gripper: that many
  points of its 0–100 range). With `--robot.max_relative_target=3` no joint is sent more than 3° ahead of
  where it is, so it moves at most about 90° per second at 30 fps (less if the extra motor read per step
  slows the loop). Add it to the `lerobot-rollout` command that runs a policy for
  the first time (in LeRobot 0.7, `lerobot-record` records but does not run policies), and remove it only
  once the policy has behaved at that speed.
- **Never run an untested policy at full speed.** A policy that has not been graded in simulation does not
  run on the real arm. For a policy trained on real images, grade the same recipe trained on a sim twin's
  data instead ([P8 chapter 4](../projects/p8_real_arm/04-train-both-policies.md)).
- **A stalled motor heats up.** If a joint presses against the table or an object and does not move, pull
  the power. Motors that are hot to the touch need a rest before the next session.

## The order in which to trust a policy

1. **Simulation.** Grade it with [`benchtop grade`](grading.md) on the matching task. A policy that fails in
   simulation is not ready for the real arm. A policy trained on real images cannot be graded in simulation;
   grade the same recipe trained on a sim twin's data instead, as
   [P8 chapter 4](../projects/p8_real_arm/04-train-both-policies.md) does and chapter 5 checks before the
   first run.
2. **Calibration.** Run [`benchtop real calib-check`](../reference/calib-check.md); it is read-only unless you
   add `--allow-motion`, and then it shows its own safety checklist and asks you to confirm every item
   before anything moves. Fix any joint it flags before recording or evaluating.
3. **A slow first run.** Run the policy with `--robot.max_relative_target=3` while you hold the power plug,
   on one trial, with only the mat and the task's objects on the table.
4. **The evaluation.** [`benchtop real eval`](../reference/real-eval.md) never moves or reads the arm: it plans
   and records the trials while your own LeRobot command runs the policy. Stop a trial at once, by pulling
   the plug, if the arm heads for anything that is not the task, and record it as a `safety_stop`.

## After something goes wrong

If the arm hit something, was moved by hand while powered, or a joint slipped, assume its calibration has
changed: run `benchtop real calib-check` again before the next trial. A trial stopped for safety is recorded,
not repeated (see [Real evaluation](../reference/real-eval.md)); a run of many safety stops says the policy
is not ready, which is the result.
