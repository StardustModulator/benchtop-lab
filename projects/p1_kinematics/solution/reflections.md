<!-- SPDX-License-Identifier: CC-BY-4.0 -->

## failure_modes

My expert succeeded on 88 of 100 `noise` episodes (action noise at severity 2), a rate of 0.88 with a 95 %
interval from 0.80 to 0.93, against 100 of 100 on `nominal`, `mass` and `friction`. The stage funnel shows
where the twelve failures began: all 100 episodes reached `reach`, 93 reached `grasp`, 89 `lift` and 88
`hold`. The report card puts 7 failures in `missed_grasp`, 3 in `dropped_in_transport`, 1 in
`unstable_grasp` and 1 in `timeout_hesitation`.

The most common failure is a missed grasp that began in `reach`: the episode never reached `grasp`, so the
jaws closed without pinching the cube between them. I replayed one of these seeds outside the grader with
the same noise and printed every state change (`reference/failure-evidence.txt`). The TCP was 1.5 mm from
the grasp point when the gripper closed, yet the reading settled at 7.7, above my threshold of 5, so the
expert believed it held the cube and lifted without it. A firm pinch across two faces reads about 17.4
(chapter 5). The second most common failure, a drop in transport, began in `grasp`: the cube was pinched
and off the table, then slipped out during the lift, which is what a pinch near an edge does under load.

The mechanism is the size of the noise. Severity 2 adds Gaussian noise with a standard deviation of 0.5 to
1.0 degrees to every joint target, every step. My `jacobian()` at a grasp pose 22 cm in front of the base
gives 3.2, 3.2, 4.5 and 2.8 mm at the tool-centre point per degree of the first four joints: 7.0 mm
root-sum-square when each joint is off by an independent degree, 10.4 mm when all five are off by +1
degree together. So a one-sigma error at the pinch is several millimetres, larger than my 4 mm arrival
tolerance, and a few such errors in one direction put a jaw on an edge of the 30 mm cube instead of across
its faces.

The change I propose is to trust the gripper reading more strictly: count the cube as held only when the
reading settles above about 12, and treat a reading between 5 and 12 as a bad pinch, so the expert opens
and re-plans while the cube is still on the table. The evidence would be `practice.yaml`: today the
expert scores 28 and 16 of 30 under noise severities 2 and 3 (`reference/practice.txt`). Because 30
episodes give wide intervals, I would want severity 3 to rise to about 24 of 30 or more before believing
it, with `nominal` still at 30 of 30. The change could break episodes where a cube is held firmly but
reads below 12: those would now retry for nothing. A retry is expensive. In my replay of the
`timeout_hesitation` seed the expert reopened at step 105 and only lifted again at step 216, 111 steps
later; it held the cube at step 277, close to the 300-step limit, so one extra retry turns a slow success
into a timeout.
