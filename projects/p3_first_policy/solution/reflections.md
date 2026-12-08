<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
The instructor's reference answers for P3 (the grader ignores this comment). Every number comes from the
reference run: reference/scaling.json, reference/grade.txt and baselines/calibration/p3-lesson.json and
p3-seeds.json. A learner's own run gives other numbers, so an answer copied from here is easy to spot.
-->

## exam_comparison

On the 100 exam seeds the MLP completed 54 (95% interval 0.44 to 0.63) and ACT 26 (0.18 to 0.35). The
difference is +0.28 with a 95% interval of +0.14 to +0.40, so it excludes zero: on this task and this CPU
budget the MLP is genuinely better, not luckier. The stage funnels show where. Both policies reach the cube
almost every time (99 and 97), but the MLP enters the grasp stage 72 times and ACT only 31; ACT's failures
are almost all `missed_grasp` (66 of 74), while the MLP's are spread over missed grasps (19), jitter (14),
drops in transport (6) and unstable grasps (5). Once ACT has the cube it nearly always finishes (31 grasps,
26 successes). One cause in the training setup is the budget: ACT saw 8,000 × 32 samples, about 2.4 passes
over the data, against the MLP's 49, so it may simply be under-trained at the moment that needs precision,
closing the gripper. I would test it by training ACT for 32,000 steps with everything else fixed and
practice-grading both checkpoints on the same 30 `val` seeds before touching the exam again.

## scaling_prediction

- 25 demonstrations: 3 of 30
- 50 demonstrations: 6 of 30
- 100 demonstrations: 9 of 30

Why: the 400-demonstration MLP completed 14 of 30 practice seeds, so I expect fewer with less data, but not
in proportion. With 20,000 steps at every size, 25 demonstrations are seen about 790 times, so the network
memorises those trajectories and has few recoveries to copy once it drifts off them: compounding error
should hit hardest there. Each doubling adds new cube and box positions and more pushed-and-recovered
moments, so I expect roughly three more successes per doubling, flattening towards 400.

## scaling_explanation

The MLP completed 3 of 30 practice seeds with 25 demonstrations (95% interval 0.03 to 0.26), 3 of 30 with
50 (the same), 10 of 30 with 100 (0.19 to 0.51), and my chapter 2 policy, trained on 400, completed 14 of 30
(0.30 to 0.64). I predicted 3, 6 and 9. The 25 and 100 points came out close to my guesses; the 50 point did
not move at all, where I expected a steady rise.

The intervals support less than the curve suggests. The difference between 100 and 25 demonstrations is
+0.23 with a 95% interval of +0.02 to +0.42: just resolved, and only just. The difference between 25 and 50
is zero, with an interval of -0.17 to +0.17, so 30 seeds cannot tell me whether 50 demonstrations helped a
little or not at all. The step from 100 to 400 is +0.13, interval -0.11 to +0.36: not resolved. So the one
claim I can make is that somewhere between 25 and 100 noise-injected demonstrations the policy got
better; the flat stretch at 50 and the flattening towards 400 may be noise.

This fits compounding error and covariate shift. A behaviour-cloning policy only knows the states its
demonstrations visited; at 25 demonstrations each frame was seen about 790 times, so the network fits those
few trajectories and has little to say once a small error takes it somewhere new. The noise-injected
demonstrations show recoveries from exactly such drifts, so each extra demonstration adds both coverage and
corrections, which is why I would expect more of them to keep helping, unlike chapter 4's 1,000 clean
demonstrations, which scored only 35 of 100 on the exam. More clean data adds coverage without corrections.
A different policy is the other lever, but not the first one I would pull here: ACT on the same 400
demonstrations completed 26 of 100 exam seeds, failing almost only at the grasp, so on this CPU budget
switching to ACT would not help, and more of the right data is the cheaper bet.

The experiment I would run next is the same recipe at 200 and 800 noise-injected demonstrations, graded on
more `val` seeds than 30. The step I most want to know about, 100 to 400, was +0.13. Around success rates
of 0.33 and 0.47, the 95% interval of a difference is about 1.96 × √((0.22 + 0.25) / n) wide on each side,
so excluding zero at +0.13 needs n ≈ 110 seeds per point, and detecting it four times out of five needs
about 220. I would also train each size with three seeds, because training-seed variance is not in these
intervals: the 400-demonstration recipe scored 54, 56 and 59 of 100 on the exam with three seeds. A second,
smaller experiment would test my clean-versus-noise claim directly: 100 clean against 100 noise-injected
demonstrations, same recipe, same seeds.
