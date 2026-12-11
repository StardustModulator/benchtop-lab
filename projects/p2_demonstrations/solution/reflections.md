<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
The instructor's reference answers for P2 (the grader ignores this comment). The numbers come from the
lesson's reference runs (reference/runs.json) and from the doctor's report on the exam of exam.yaml's seed.
A learner's own runs give other numbers, so an answer copied from here is easy to spot. Only an instructor
should read the costs answer before the exam: it names the three planted problems.
-->

## consistency

The expert is far more consistent. Its 100 episodes are 259 or 260 frames long (93 of them 260), the doctor
scored them 100/100 with no finding, and D10 sees one strategy: the same grasp, the same lift, the same
timing every time. My ten teleoperated episodes run from 187 to 285 frames (2,364 in all, about 236 on
average), and before trimming D4 named episodes 0, 2, 4 and 8, each still for 1.5 s at the start (score 96).
The variation is speed and hesitation, not strategy: D10 found no second route. A policy trained on the
expert learns one timing and one path, which is easy to copy but brittle if anything differs. A policy
trained on my episodes would also learn to wait at the start, because every still frame is a training
example whose target is "do nothing", and it would average my uneven speeds into one middling speed.
Trimming cut 16 frames from each paused episode (2,300 frames left, score 100, all ten episodes kept): the
waiting is gone, but the spread of 187 to 285 frames remains, which is harmless as long as every route
agrees.

## costs

**flipped-gripper (D5, all 20 episodes).** The finding says: "In 20 of 20 stretches where the gripper is
held still against something, the command is more open than the measured opening." A gripper closing on an
object stalls short of a more closed command, so here the numbers mean the opposite of what they should. To
confirm it in the data, I would compare gripper.pos at those stretches, while the cube is held, with its
value at the start of an episode, when the jaws are open. A policy would learn that a high value means
grasp, so on a correctly calibrated arm it would open exactly when it should close and never pick anything
up. Fix: store 100 − gripper.pos in both state and action and recompute the statistics; no episode needs
deleting.

**lagging-actions (D6, all 20 episodes).** The measured joints move 4 frames before the commands that
should cause them (the median over the episodes), which is impossible, so the action column was logged
late. A policy would learn to command where the arm already is, chasing its own state: sluggish,
oscillating control. Fix: estimate the shift in each episode (for example by cross-correlating each joint's
state with its action), move the actions earlier by it, drop the frames left without a partner, recompute
the statistics, and re-run the doctor until D6 is silent; re-record if the shift is not constant.

**same-place (D11, dataset-wide).** In 20 episodes the cube's start varies by less than 5 mm (the widest is
cube at 0.4 mm), so no episode is wrong on its own: together they teach one layout. A policy would memorise
one reach and fail as soon as the cube is elsewhere. Filtering cannot fix a dataset-wide problem; the only
fix is to re-record with the cube spread over the whole region, until D11's grid shows at least 8 of 9 cells
covered.
