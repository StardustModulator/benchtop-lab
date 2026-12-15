<!-- SPDX-License-Identifier: CC-BY-4.0 -->

> **An example answer, not a real run.** No SO-101 was available when P8 was written (D5), so this answer is
> about a made-up hand-in: the one P8's tests build and grade (`tests/plugins/p8_hand_ins.py`). Its numbers
> are that hand-in's (14 of 20 real trials; failures in C1, C3 and A3, two each, all `missed_grasp`; the twin's
> checkpoint at 71 of 100 nominal seeds), and what its videos "show" is invented to match. Read it for the
> shape and depth of an answer; quote your own numbers, zone table and videos in yours.

## zones

The map shows three weak zones. C1 (far left) failed two of its three trials, and C3 (far right) and A3
(near right) failed both of theirs; every other zone succeeded in every trial. Two or three trials per zone
are far too few to rank one zone above another, so I read the map for patterns, against the mat's zone table.

The first pattern is distance and angle together. Row C is 280–286 mm from the base, near the end of the
arm's comfortable reach, but C2, straight ahead, succeeded in both trials; only the two corners failed. The
corners are the farthest zones *and* the furthest off the straight-ahead line, so they need the most
shoulder rotation at the longest reach, and an error at the shoulder moves the gripper further the longer
the reach. The second pattern is one-sided: A1 and A3 are mirror images, both 171 mm out and only just
inside the region where demonstrations start, yet A1 succeeded twice and A3 failed twice.

All six failures are logged as `missed_grasp`, and the videos add the detail. In C1 and C3 the jaws close
about a centimetre short of the cube's near face and lift nothing. In A3 the gripper reaches the cube but
closes on a corner and the cube slides out; in both A3 videos the lamp's reflection sits on the cube's top
face, which it does not in A1's.

My demonstrations followed chapter 3's plan of about six per zone, but watching the far-corner episodes back,
several start with a pause and a correction before the reach, so the policy saw fewer clean far-corner
reaches than central ones. I would add demonstrations in C1 and C3 first, because both far corners failing the
same way, while their neighbour C2 succeeds, is a pattern; for A3 I would fix the light before recording more.

## sim_vs_real

The twin's checkpoint succeeded on 71 of P4's 100 nominal exam seeds: 71%, with a 95% Wilson interval of 61%
to 79%. The real policy, trained with the same recipe on my real demonstrations, succeeded in 14 of 20 trials:
70%, interval 48% to 85%. In chapter 4 I predicted the real arm would do clearly worse, by about twenty
points, because the simulator's images are so much cleaner than my camera's.

The point estimates are almost the same and the intervals overlap almost completely, so these runs show no
gap. They also cannot rule one out: twenty trials leave room for a real rate up to about twenty points
below the twin's. And the two were measured differently, the twin on P4's held-out exam layouts and the real
arm on the mat's fixed crosses, two or three per zone. The honest reading is "no measurable difference",
not "the real arm is as good as the twin".

Two differences between the twin and my bench could still cost something, and the failures point at them.
The first is the light. The twin's scenes are lit identically in every episode; my bench has one lamp to the right, and the A3
videos show its reflection on the cube's top face exactly where the gripper misjudged the grasp, while A1,
the mirror-image zone, has no reflection and no failure. The second is the far corners. The twin's arm goes exactly where
it is told; my arm's gears have a little play, and play at the shoulder moves the gripper further the longer
the reach, so it shows most in C1 and C3, which need the most shoulder rotation at the longest reach. That
fits jaws closing a centimetre short of the cube. My
calibration is not a good suspect. Its largest offset, 2.4° at the elbow, was there when I recorded and
when I evaluated (I never recalibrated, and `calib_matches_eval` shows the checked file is the one the trials
ran with), so the policy learnt and ran with it; and the leader–follower offset does not reach the twin at
all, which copies the leader's numbers. Nor did the twin show an offset both arms share: folded to the
twin's start pose, my leader and the simulated arm matched by eye, which the two-arm check could not have
told me.

One experiment would separate the two, after the hand-in so the graded run stays as it is. Keep the policy,
the calibration and the cube, put a diffuser on the lamp, and run a new 20-trial evaluation in a fresh
folder. If the light was the cause, A3's grasps should stop slipping while the far corners still fall
short; if not, both patterns stay. Twenty trials cannot measure a change of a few points in the overall
rate, so I would judge it by the failure categories and the videos zone by zone, and only then pay for a
larger run.
