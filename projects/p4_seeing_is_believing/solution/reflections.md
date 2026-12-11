<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
The instructor's reference answers for P4 (the grader ignores this comment). No trained act_vision and
act_front_only pair has been graded for the reference yet: the bars are provisional and the build machine has
no GPU (ADR-051, decision D11). So the success counts below are a WORKED EXAMPLE, not a measurement: invented
for 100 exam episodes per suite to show the reasoning a strong answer gives, with intervals computed exactly
as the report card computes them (Wilson for each rate, Newcombe for each difference). Every other number is
measured and recorded: the pixel changes are reference/pixel-change.json (chapter 5), the token grid is
reference/act-size.txt (chapter 2) and the contrast change is reference/see-by-hand.txt. Replace the worked
example with a recorded grade when a trained pair is adopted (tests/test_p4_solution.py pins these numbers).
-->

## predictions

Before grading (worked example). act_vision: nominal 75 %, lighting 50 %, camera_pose 60 %, distractors
70 %. Lighting will cost it most: at severity 2 it visibly changes 91.1 % of the front image's pixels and
88.2 % of the wrist image's, while augmentation's contrast range moves the same frame by only 6.7 levels with
no pixel visibly changed, so training never showed it anything like it. Distractors change 2.2 % of the front
image and should cost least, unless the policy keys on "the only coloured blob". The wrist camera should add
about 10 points on nominal, 5 on lighting (both cameras are hit), 25 on camera_pose (the wrist view does not
move at all) and 5 on distractors.

After grading. The ranking held: lighting cost most (77 % → 52 %) and distractors least (74 %). I was close on
nominal (77 %) and lighting, and slightly pessimistic on camera_pose (58 %, within a few points). The wrist
gain on camera_pose, 27 points, matched; the gains elsewhere were all within noise, as the ablation shows.

## ablation

Worked example, 100 exam episodes per suite and policy, on the same seeds.

| Suite | act_vision | act_front_only | Difference (Newcombe) |
| --- | --- | --- | --- |
| nominal | 77/100 (0.68–0.84) | 66/100 (0.56–0.75) | −0.02 to +0.23 |
| lighting | 52/100 (0.42–0.62) | 47/100 (0.38–0.57) | −0.09 to +0.18 |
| camera_pose | 58/100 (0.48–0.67) | 31/100 (0.23–0.41) | +0.13 to +0.39 |
| distractors | 74/100 (0.65–0.82) | 69/100 (0.59–0.77) | −0.07 to +0.17 |

Only camera_pose shows a real difference: its interval for the difference excludes zero, so the wrist camera
is worth at least 13 points there. On nominal the 11-point gap is suggestive but the interval touches zero,
so on 100 seeds it could be noise; on lighting and distractors the wrist adds nothing measurable.

Why there. camera_pose moves the front camera, so 26.4 % of the front image visibly changes, but the wrist
camera rides on the arm and its image does not change at all (0.0 %). A policy with the wrist view still has
16 tokens describing the gripper and the cube exactly as in training; the front-only policy has only tokens
whose positions on the 4 × 4 grid have all shifted. Each token covers a 32 × 32 block, so a few pixels of
camera shift move the cube into a neighbouring cell, and the front-only policy reads that as the cube being
somewhere else: in its failure videos it closes the gripper beside the cube (missed_grasp). Lighting is
different: it changes both cameras almost equally (91.1 % and 88.2 % visibly changed), so the second camera
brings no unchanged evidence and both policies fall by about 20–25 points; the failures are mostly
missed_grasp near the cube for both, where the darker frame hides the cube's edge. Distractors change 2.2 %
of the front image, and both policies mostly ignore them.

Shortcut. The front-only policy may have learned "move towards the reddest block of pixels in this region of
the image", an absolute image position rather than the cube itself: that works until the camera moves. A
test: grade both policies on camera_pose at severities 1 and 3 and on textures; a policy that uses image
position should fall steadily with severity while act_vision stays flat.
