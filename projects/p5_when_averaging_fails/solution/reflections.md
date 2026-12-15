<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
The instructor's reference answers for P5 (the grader ignores this comment). No trained Diffusion Policy and
ACT pair has been graded for the reference yet: the GPU bars are provisional and the build machine has no
GPU (ADR-051). So these answers are written for the graded run that does exist, chapter 3's practice grade
of the two scripted stand-ins (reference/stand-ins-results.json, read by mode_coverage.py in
reference/mode-coverage.txt): LeftOnly graded as `diffusion` and AverageOfTwo as `act`. The reasoning is the
one to write about your own policies; every number below is from those records or chapter 4's
reference/policy-facts.txt, and yours will differ.
-->

## predictions

What a learner would write before grading these two, from chapter 2's blend sweep (reference/blends.json),
where every blend weight from 0.2 to 0.7 failed on all ten seeds. For the stand-in graded as `act`, which sends the average of the left
and right experts' commands: success 0 of 30, no successes and so no route share, and 100 % of its episodes
touching the wall, because the average of "go left" and "go right" is "go straight", and straight is where
the wall is. For the stand-in graded as `diffusion`, which always takes the left route: success close to
30 of 30, a left share of 1.00 (so Merit's mode coverage fails, since the right route has less than 25 % of
the successes), and close to 0 % touching the wall. I expected them to differ completely, not slightly:
averaging two good answers gives one bad answer, while committing to one good answer is always safe here.

After grading: all held. `diffusion` succeeded 30 of 30 (0.89 to 1.00) with every success on the left; `act`
succeeded 0 of 30 and touched the wall in all 30 (0.89 to 1.00). What I had not predicted was how long the
averaged arm stays on the wall: a median of 286.5 of the episode's 450 steps, so it keeps pushing against it
for most of the episode rather than bouncing off.

## collisions

Both policies took the same path: the CPU path from the object poses, since both stand-ins steer from the
simulator's cube and wall positions, so the comparison is between ways of choosing actions, not between
inputs. The `diffusion` stand-in touched the wall in 0 of 30 episodes (95 % interval 0.00 to 0.11) and the
`act` stand-in in 30 of 30 (0.89 to 1.00). Newcombe's interval of the difference, `diffusion` minus `act`,
is −1.00 (−1.00 to −0.84). It excludes zero by a wide margin, so this is a real difference and not noise from
30 seeds.

Why does the `act` stand-in touch the wall? It is what ACT would do if it averaged: it sends the mean of the
two experts' commands, straight down the middle. A trained ACT need not do that, and the exam is what
decides. ACT acts with its latent fixed at zero, so it is deterministic, and its reconstruction loss is the
mean absolute error, whose best single answer is the median: with routes split even slightly unevenly it
predicts collapse onto the more common route, not the average. If the KL term wins (posterior collapse),
zero tells it nothing about routes, and its 50-action chunks then help it commit to whatever it starts. So a
trained ACT may collapse rather than average, and the predictions above would then fail in the other
direction: few collisions, one route. Diffusion Policy instead samples: it starts from noise and removes it
in small steps, and each step moves towards the average of only the demonstrations that could have produced
the current noisy sequence, so the sample ends inside one route (the `denoise_by_hand.py` exercise shows this
on one number: one step lands all its samples in the wall, ten steps almost none). Chapter 2's figure of
the cube's path from above shows where the averaged command fails: it carries the cube straight at the
middle of the wall and holds it there (277 steps on seed 0; a median of 286.5 over the 30 practice episodes). To make a policy commit I would sample ACT's
latent instead of fixing it at zero, at the risk of switching routes between chunks halfway round; recording
only one route would stop the collisions too, but it would also fail Merit's mode coverage by design.

The cost runs the other way. With 50-action chunks ACT runs its network about 6 times in an episode of a
demonstration's length (about 290 steps, chapter 4). The recipe's Diffusion Policy executes 32 of each 64
predicted actions and denoises in 10 DDIM steps, about 10 calls and 100 U-Net passes per episode (1,000 with
the default 100 DDPM steps). Here the cheaper policy also collided in every episode, but its cost is not the
reason: the collisions come from averaging, and the `act` stand-in is not a network at all. On a real pair,
the question is whether ACT's six passes buy the same routes as Diffusion Policy's hundred.

The `diffusion` stand-in also shows the other failure this project measures: it never touches the wall, but
it took the left route in all 30 successes (left share 1.00, 0.89 to 1.00), so it misses Merit's mode
coverage. A policy that collapses onto one mode is safe here, but it has not learned the distribution.
