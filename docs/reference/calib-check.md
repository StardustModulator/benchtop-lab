---
title: Calibration check
description: What benchtop real calib-check measures on a real SO-101 leader and follower, how the passive and active checks work, what the report says, and how to rehearse it without an arm.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Calibration check

`benchtop real calib-check` tells you whether your SO-101 leader and follower agree about where their joints
are. It reads both arms while they stand in the same pose and reports, joint by joint, how far apart their
readings are. A pair that disagrees by a few degrees teaches a policy the wrong joint angles, so project P8
asks for under 3° on every joint before you record a real dataset.
{ .lead }

Four terms carry this page:

- **Calibration** is what `lerobot-calibrate` records for an arm: for each joint, which motor reading means
  "the middle of its range" (0° in LeRobot's units) and how far the joint can turn. It is saved as
  `<id>.json`, and the motors hold a copy.
- An **offset** is the follower's reading minus the leader's reading, with both arms in the same physical
  pose. With perfect calibrations every offset is 0.
- The **threshold** is the offset a joint must stay below to pass: 3° for the five arm joints and 5 points of
  opening for the gripper (0 closed, 100 open). A joint passes while its largest offset stays below it; an
  offset equal to the threshold fails.
- A **reference pose** is one of the seven poses the check asks for. Together they move every joint well away
  from the middle of its range.

## Why the arms must be posed, not teleoperated

Comparing readings while the follower copies the leader would show nothing. A servo stops where its *own*
reading equals the command, so a badly calibrated pair reads the same numbers while standing in two visibly
different poses (the dataset doctor's [D17](dataset-doctor.md#d17) runs into the same fact). The check therefore
needs the two arms in the same *physical* pose, side by side, and you are the one who makes them match.

## Rehearse it first

You can walk through the whole check without an arm. `--rehearse` reads two simulated arms whose calibrations
differ by known amounts: the simulated follower's elbow is about 4° off.

```bash
benchtop real calib-check --rehearse
```

Press Enter at each of the seven poses. The end of a real rehearsal run (seed 0) looks like this:

```text
✕ fail Calibration check · passive mode, 7 poses (rehearsal: simulated arms)
1 joint is at or above the threshold: elbow_flex (4.6° in wrist-other-way).

Joint          Mean offset  Largest  Threshold  Worst pose       Status
shoulder_pan         +0.2°     0.9°         3°  base-one-side    ✓ pass
shoulder_lift        −1.6°     1.9°         3°  calibration      ✓ pass
elbow_flex           +4.1°     4.6°         3°  wrist-other-way  ✕ fail
wrist_flex           +0.8°     1.4°         3°  base-one-side    ✓ pass
wrist_roll           −1.0°     1.3°         3°  base-other-side  ✓ pass
gripper             +1.8 %    2.4 %        5 %  wrist-one-way    ✓ pass

Next: recalibrate the arm you trust less (offsets cannot say which), then run the check again; the commands
are in the Markdown report.
Wrote outputs/benchtop/real/calib-check/calib-check.json
Wrote outputs/benchtop/real/calib-check/calib-check.md
```

The *mean offset* is the calibration's bias; the *largest* offset decides the status, because one pose far off
is enough to mislead a policy in that part of the workspace. The other joints are not exactly 0 because a
hand never matches two arms perfectly (the rehearsal models a few tenths of a degree of that) and readings
carry a little noise.

## Check your own arms

You need both arms calibrated (`lerobot-calibrate`), plugged in and powered, and their ports
(`lerobot-find-port`). Place the arms side by side so you can compare them by eye.

```bash
benchtop real calib-check \
  --follower-port /dev/ttyACM0 --follower-id my_follower \
  --leader-port /dev/ttyACM1 --leader-id my_leader
```

**Passive check (the default).** Nothing is written to either arm: no torque change, no calibration, no
motion. For each pose the command says what to do, for example *"From the calibration pose, turn the base
about 45° to one side"*, and shows the pose's joint values as a guide. Move both arms into the pose, match
every joint by eye, keep them still and press Enter. The check reads both arms 15 times over half a second;
if either arm moved, it asks again. Type `q` and Enter to stop.

The follower's motors must have their torque off, so you can move it by hand. If a LeRobot command left it on,
the check stops and says so: hold the follower, unplug its power for five seconds and plug it back in.

**Active check (`--allow-motion`).** Posing the follower by hand is fiddly; with `--allow-motion` it drives
itself into each pose and you only match the leader to it. Before anything moves, the command shows a safety
checklist and continues only if you type `yes`:

1. The follower is clamped to the table and nothing (cables, cameras, objects, hands) is within its reach.
2. You can reach the follower's power plug: unplugging it is the emergency stop.
3. You will keep your fingers away from the joints and the gripper while it moves (pinch points).
4. The follower rests folded down on its rest now; it will drive back here at the end and then go limp.
5. You have read the follower's calibration report from the passive check, or accept that a badly calibrated
   follower may move further than expected.

The follower must start folded down on its rest (shoulder_lift at most −60°, elbow_flex at least 60°) with its
torque off; otherwise the check refuses to move it and says what to do. It then writes LeRobot's standard motor
settings (position mode, PID gains, gripper current limits, the same as `lerobot-record`) and moves along
straight lines in joint space at no more than 30° per second (at most 1° per command). Turning the torque on
never makes it jump: its goal is set to where it already is first. If any joint falls more than 10° behind
where it was sent (something blocks it), all motion stops and the follower holds where it is. At the end, or
when you stop (`q`, or Ctrl-C), it drives back to where it started from the last goal it was sent; trouble on
the way back (a second Ctrl-C, a lost connection) makes it hold where it is instead. Either way the command
asks you to hold it, and only then turns the torque off. The report then also lists each pose's *tracking error*, how far below its goal the follower
settled (mostly gravity); it does not count towards the verdict.

The seven poses and every path between them stay at least 5 mm above the table and clear of the arm itself in
the simulated SO-101; so do the way from every folded rest the arm can take to the first pose, and the way
back from every pose.

## The report

Every run writes two files to `--out` (default `outputs/benchtop/real/calib-check`):

- `calib-check.md`, for people: the verdict, the per-joint table, what to do next (with the exact
  `lerobot-calibrate` commands when a joint fails), each pose's offsets, notes, and the two arms with their
  calibration files.
- `calib-check.json`, for tools: a `CalibCheckReport` (schema
  [`calib-check.schema.json`](schemas/calib-check.schema.json)). It records the SHA-256 of both calibration
  files, so a later real evaluation can show it used the same calibrations. Loading the file recomputes every
  offset, mean, largest offset, worst pose, status and the verdict from the readings and refuses a file whose
  numbers disagree, so an edited number does not load as a pass.

The exit status is 0 when every joint passes, 1 when one fails and 2 when the check could not run (missing
calibration, wrong port, an arm's torque on, contact lost) or was stopped.

## When a joint fails

An offset compares two arms, so it cannot say which arm is wrong. Recalibrate the one you trust less, and
sweep every joint firmly to both of its stops when `lerobot-calibrate` asks: for five joints, 0° is the middle
of the range swept, so a sweep that stops short moves it. Only `wrist_roll`, which turns all the way round,
takes 0° from the pose held at the start, so hold it straight. Then run the check again. A note saying a joint *read outside the SO-101's
limits* points at the arm whose reading is out of range: recalibrate that one.

The check is the *relative* part of the calibration check in the plan: it catches the two arms disagreeing.
Offsets the two arms share (both a few degrees off in the same way) need an absolute reference; that part
will use the grid mat's touch points T1 and T2 and is a planned follow-up (ADR-049).

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--follower-port`, `--follower-id` | | The follower's serial port and calibration id |
| `--leader-port`, `--leader-id` | | The leader's serial port and calibration id |
| `--follower-calibration-dir`, `--leader-calibration-dir` | LeRobot's | Folders of the calibration files |
| `--allow-motion` | off | The active check (safety checklist first) |
| `--rehearse` | off | Two simulated arms; no hardware |
| `--seed` | 0 | A rehearsal's reading noise and hand error |
| `--threshold` | 3 | Arm-joint threshold, degrees |
| `--gripper-threshold` | 5 | Gripper threshold, points of opening |
| `--out` | `outputs/benchtop/real/calib-check` | Where the two report files go |

Reading a real arm needs LeRobot's motor driver, which Benchtop Lab does not install by default:

```bash
uv pip install "lerobot[feetech]>=0.7,<0.8"
```

For the Python side, see [`benchtop_real`](api/benchtop_real.md) and `connect_so101` in
[`benchtop_core.compat`](api/benchtop_core.md).
