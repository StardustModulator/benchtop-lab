---
title: "P8 · 1. Calibrate and check"
description: What an SO-101 calibration is, the ways it goes wrong, and how to check that your leader and follower agree to within 3° on every joint before you record a single demonstration.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Chapter 1
{ .eyebrow }

# Calibrate and check

The SO-101 comes as a pair. The **follower** is the arm with the gripper that does the task; the **leader**
is the arm you move by hand, and the follower copies its joint angles. A policy learns joint angles recorded
from the leader and sends them to the follower. If the two arms disagree about
what "30°" means, every demonstration teaches the follower a pose that is a little wrong, and no amount of
training fixes it. This chapter makes sure they agree before anything else happens.
{ .lead }

## What a calibration is

Each joint of an SO-101 is a Feetech STS3215 servo. Its **encoder** reports the shaft's angle as a raw count
from 0 to 4095 per turn; it knows nothing about degrees, or about where "straight" is for your arm.
**Calibration** (`lerobot-calibrate`) is the mapping from those counts to the numbers a policy sees. LeRobot
asks you to hold every joint near the middle of its range (this sets each motor's *homing offset*, so the
counts do not wrap round inside the range), then to move each joint through its full range while it records
the lowest and highest count. For four of the five arm joints, **0° is the middle of the range you swept**:
halfway between the two counts it recorded. `wrist_roll`, which can turn all the way round, takes its 0° from
the pose you held, and the gripper maps its swept range to 0 (closed) to 100 (open). The result is one small
JSON file per arm, named by the id you gave it, in
`~/.cache/huggingface/lerobot/calibration/`.

Benchtop Lab uses LeRobot's "new calibration" convention throughout: arm joints in degrees with 0° at
mid-range, the gripper from 0 (closed) to 100 (open). The simulator uses the same numbers, which is what lets
one policy format serve both (chapter 2).

## How calibrations go wrong

Three ways, in the order you are likely to meet them:

1. **A sweep that stopped short.** If you did not push a joint all the way to its mechanical stop at one
   end, the recorded range is too narrow on that side and its middle, 0°, moves by half the shortfall: stop
   8° short and that joint reads 4° off. Two arms swept differently read the same number while standing in
   two visibly different poses. (For `wrist_roll`, the held pose itself sets 0°, so hold it straight.)
2. **Something moved after calibration.** The *horn* (the plastic disc that couples a servo's shaft to the
   next link) slips on its shaft after a knock, or a motor is replaced. The file still describes the old
   arm.
3. **The arm was recalibrated part-way through a project.** Demonstrations recorded before and after describe
   the same pose with different numbers, and a policy trained on both learns a blur of the two. The dataset
   doctor's [D17](../../reference/dataset-doctor.md#d17) looks for exactly this step in a dataset.

You cannot see 3° by watching the arms teleoperate, because a servo stops where its *own* reading equals the
command: a badly calibrated follower copies the leader's numbers perfectly and still points somewhere else.
The check below therefore puts both arms in the same *physical* pose, side by side, and compares what they
read.

## Rehearse the check

`benchtop real calib-check` walks you through seven reference poses (the calibration pose, the base turned to
each side, two folds named `half-folded` and `folded`, and the wrist turned each way) and reads both arms
fifteen times in each. Rehearse it
first on two simulated arms whose calibrations differ by known amounts.

!!! question "Predict"

    The simulated follower's elbow was calibrated about 4° off the leader's. Every other joint was
    calibrated well. With a 3° threshold, how many joints will fail? Will the elbow's *largest* offset be
    smaller than, equal to or larger than 4°, and why?

**Run.** From the project folder (press Enter at each of the seven poses):

```bash
uv run benchtop real calib-check --rehearse --out outputs/calib-check
```

The end of the output (seed 0):

```text
--8<-- "projects/p8_real_arm/reference/calib-check-rehearsal.txt"
```

**Explain.** One joint fails: `elbow_flex`, with a mean offset of +4.1° (the calibration's bias) and a
largest offset of 4.6°. The largest is above the bias because your hand never matches two arms perfectly,
and the rehearsal adds a few tenths of a degree of that, plus reading noise. The other joints stay within
2°: each carries a small calibration difference of its own (`shoulder_lift` −1.6°), well below the threshold.
The gripper is measured in points of its 0–100 opening (shown as `%`) against its own threshold of 5. The **largest** offset decides the status, because one pose far off is enough to
mislead a policy in that part of the workspace. The check cannot say *which* arm is wrong, only that they
disagree, so its advice is to recalibrate the one you trust less.

A rehearsal report says so in its first line, and P8 does not accept it: `calib_passed` counts only a check of
real arms.

## Check your own arms

**Needs your arm.** Your arms must already be assembled with their motors set up (LeRobot's SO-101 guide
and `lerobot-setup-motors`; that is not part of this project's time budget). Calibrate both with LeRobot if
you have not, sweeping every joint firmly to both of its stops. `lerobot-find-port` tells you each port
(`/dev/ttyACM0` on Linux, `/dev/tty.usbmodem…` on macOS, `COM3` and similar on Windows); pick ids you will
reuse for the whole project:

```bash
uv run lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
uv run lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=my_leader
```

Then place the arms side by side and run the passive check. It writes nothing to either arm: no torque, no
calibration, no goal positions. You move both arms by hand.

```bash
uv run benchtop real calib-check \
  --follower-port /dev/ttyACM0 --follower-id my_follower \
  --leader-port /dev/ttyACM1 --leader-id my_leader \
  --out outputs/calib-check
```

It exits with status 0 when every joint passes and 1 when one does not, and writes
`outputs/calib-check/calib-check.json` and a readable `calib-check.md` beside it. If a joint fails,
recalibrate that joint's arm and run the check again; each run replaces the report. The
[calibration check reference](../../reference/calib-check.md) explains every column, the active mode
(`--allow-motion`, which moves the follower for you after a safety checklist) and the options.

!!! tip "Keep this calibration for the whole project"

    Record, train, deploy and evaluate with the same two calibration files. The evaluation log stores the
    follower calibration's SHA-256 (a fingerprint of the file's exact bytes), so a recalibration part-way
    through shows up in your hand-in. If the arm is knocked or a trial ends in a collision, run the check
    again before the next trial (see [After something goes wrong](../../guides/real-arm-safety.md#after-something-goes-wrong)).

## What this check cannot see

An offset that **both** arms share (each a few degrees off, in the same direction) reads as agreement. The
policy would still learn and run consistently, since it never sees the true angle, but your sim twin would
not match: a pose of 0° in the simulator would be a different physical pose on your bench. The grid mat's two
ringed touch points, `T1` and `T2`, are printed for an absolute check that touches each with the closed
gripper's tip; Benchtop does not measure them yet. Until it does, chapter 2 gives you a rough check by eye: the twin
copies your leader's numbers, so if the simulated arm sits visibly apart from your leader in the same folded
pose, the leader (and, if chapter 1 passed, the follower too) carries a shared offset.

## You keep

- `outputs/calib-check/calib-check.json` and `calib-check.md`: your real arms, every joint passing, the largest
  arm-joint offset below 3°.
- The two calibration ids, which every later command uses.
