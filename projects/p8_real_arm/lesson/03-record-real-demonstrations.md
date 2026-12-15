---
title: "P8 · 3. Record real demonstrations"
description: Set up the bench to match the mat and the cameras guide, record at least 50 demonstrations on the real follower with your leader, spread over all nine zones, and check them with the dataset doctor.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P8 · Chapter 3
{ .eyebrow }

# Record real demonstrations

Your policy will only ever be as good as the demonstrations it copies. On a real arm, that means more than
moving well: the camera must not move between episodes, the light must not change, the cube must start all
over the workspace, and the calibration must stay the one you checked in chapter 1.
{ .lead }

## Set up the bench once

Do these in order, and do not change them until the evaluation in chapter 6 is finished:

1. **The mat.** Print and tape down the grid mat with the base outline under the follower's base, as the
   [grid mat guide](../../guides/grid-mat.md#lay-it-out) shows. Row `A` is nearest the robot, column `1` on
   the robot's left.
2. **The box.** Put the box beside the grid on the robot's right, its centre level with row `B`, its near
   edge about 1&nbsp;cm outside the grid. Mark its corners with tape: it goes back to exactly this spot for
   every demonstration and every trial. (The simulator moves the box every episode; your bench does not. Add
   that to your difference list.)
3. **The cameras.** Mount the front camera where the [cameras guide](../../guides/camera-and-lighting.md#the-front-camera)
   says, check that it sees all four corner markers, and fix its exposure. Mount the wrist camera if you have one.
4. **The light.** Close the curtains, or record at the same time of day, with the desk lamp as your key light.
   A policy trained in morning light can fail in the evening for no other reason.

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p8-bench">
--8<-- "projects/p8_real_arm/lesson/figures/bench.svg"
</div>
<figcaption id="fig-p8-bench">The bench from above, to scale, with the follower's base at the bottom. The
grid's nine 60&nbsp;mm zones start 130&nbsp;mm in front of the base; the box is taped beside row&nbsp;B on the
robot's right; the front camera stands beyond row&nbsp;C and to the right, aimed at zone A2. Measurements:
the <a href="../../../guides/grid-mat/">grid mat</a> and <a
href="../../../guides/camera-and-lighting/">cameras
and lighting</a> guides.</figcaption>
</figure>

Find each camera's index with `uv run lerobot-find-cameras opencv`.

## Record

**Needs your arm.** This drives the follower from the leader, so the follower moves: keep your other hand near
its power plug for the first episodes. **Fold both arms into the same pose before you start**: from the first
frame LeRobot sends the leader's pose to the follower, and a follower that starts elsewhere jumps to it at
full speed. It records 54 episodes, six per zone (see below), of at most 60&nbsp;s
each, with 20&nbsp;s after each one to reset the cube.

```bash
uv run lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30} }" \
  --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=my_leader \
  --dataset.repo_id=local/p8-real --dataset.root=outputs/real-dataset \
  "--dataset.single_task=Put the red cube in the box." \
  --dataset.fps=30 --dataset.num_episodes=54 \
  --dataset.episode_time_s=60 --dataset.reset_time_s=20 \
  --dataset.push_to_hub=false --dataset.no_stamp=true --play_sounds=false
```

The ports, ids and camera indexes are yours; everything else stays as written. Without a wrist camera, leave
out the `wrist` entry (and record the twin with `--cameras front`, chapter 2). `--dataset.push_to_hub=false`
keeps the dataset on your disk (LeRobot uploads by default), and `--dataset.no_stamp=true` keeps the repo id
exactly `local/p8-real` (LeRobot otherwise appends the date and time), which chapter 4 relies on.
The keys are the same as in the twin: → ends an episode and keeps it, ← records it again, Esc stops. To add
the episodes still missing after a stop, run the
command again with `--resume=true` and `--dataset.num_episodes` set to the number missing.

When the command ends, normally or with Esc, LeRobot turns the follower's torque off and a raised arm drops:
bring it down to rest on the table before the last episode ends, and keep the area under it clear.

## Where each demonstration starts

The evaluation in chapter 6 puts the cube on each of the nine zone crosses. A policy does best where it has
seen demonstrations, so cover every zone, evenly:

- **Six episodes per zone, 54 in all.** Go zone by zone (`A1` to `C3`) and keep a tally.
- **Vary the cube a little inside the zone.** Keep its centre within about 1&nbsp;cm of the
  cross (the corner ticks outline the 3&nbsp;cm cube's footprint exactly, so let it overlap them a little),
  turned by up to about 15°. Centring it exactly every time teaches
  the policy one spot, and here the doctor cannot warn you: its coverage check,
  [D11](../../reference/dataset-doctor.md#d11), needs the cube's position, which a real recording does not
  store. Your tally is the coverage check.
- **Start from the folded pose**, as in the twin, and finish the same way every time: cube in the box, gripper
  open, arm lifted clear, then →.
- **Keep failures out.** If you drop the cube, press ← and record the episode again. The dataset should show
  the policy only what you want it to copy.

## Check it with the doctor

The **dataset doctor** (`benchtop data check`) reads a dataset and reports what would hurt a policy trained on
it; you met it in P0 and P2. P8's Pass asks for no *errors*. That is a floor, not a clean bill of health.

!!! question "Predict"

    The practice dataset below has two problems planted in it, both common on real arms: the gripper is
    recorded the wrong way round, and the wrist was recalibrated (it reads 12° off) before *every* episode.
    Which checks will flag them, at what severity, and will the dataset pass P8's "no errors" bar?

**Run.** Write the practice dataset (synthetic, no cameras) and check it:

```bash
uv run benchtop data broken recalibrated-arm flipped-gripper --out outputs/practice-dataset
uv run benchtop data check outputs/practice-dataset
```

```text
--8<-- "projects/p8_real_arm/reference/doctor-practice.txt"
```

Only the gripper was caught. Check again against the arm's earlier fingerprint, which `benchtop data broken`
saved with the dataset (the doctor's [D17](../../reference/dataset-doctor.md#d17) section shows how to save
one from a dataset of your own):

```bash
uv run benchtop data check outputs/practice-dataset \
  --calibration-reference outputs/practice-dataset/meta/benchtop/calibration-reference.json
```

```text
--8<-- "projects/p8_real_arm/reference/doctor-practice-reference.txt"
```

**Explain.** Both problems are *warnings*, so the dataset passes `--fail-on error`, and it would meet P8's
`doctor_errors` bar while teaching a policy a backwards gripper and a wrist 12° off. The first check misses the
recalibration because it is in every episode: D17 looks for a step *between* episodes, and there is none.
Only a reference from before the change shows it. Read every warning in your report and fix what it names
before you train; the bar is there to stop the worst datasets, not to approve the rest.

Now check your real dataset, decoding the videos so the camera checks (D13–D15) run too, and save the report
for the hand-in (not run while writing this lesson: it needs your recording):

```bash
uv run benchtop data check outputs/real-dataset --video --out outputs/real-dataset-doctor
```

## You keep

- `outputs/real-dataset/`: at least 50 demonstrations, about six from each zone.
- `outputs/real-dataset-doctor/doctor-report.json` (and `doctor-report.md`): no errors, and every warning
  read, then fixed or explained.
