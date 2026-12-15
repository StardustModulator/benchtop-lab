---
title: Failure taxonomy
description: The ten ways a graded episode can fail, how the grader tells them apart, and what usually fixes each.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Failure taxonomy

A success rate says *how often* a policy fails. The failure taxonomy says *how*. The grader puts every failed
episode in one of ten categories, using only what the simulator reported at each step, so a report can say
“most failures are missed grasps” instead of “62% success”.
{ .lead }

## How an episode is classified

While an episode runs, the grader keeps a short **trace** (a record of a few numbers per control step): the
furthest **stage** the task has reached (for `pick_place`: reach, grasp, transport, place, release), the six
measured joint positions, and running counts of drops and obstacle contacts. When the episode fails, the trace
goes through twelve rules in a fixed order, and the first rule that matches names the category. Successful
episodes get no category, and neither do episodes the policy itself ended by raising an error: there is no
behaviour to name.

The order matters. A policy that shakes so hard that it drops the cube is a `jitter` failure, not a drop: the
earlier rule names the cause rather than the consequence.

| Order | Category | Matches when |
| ---: | --- | --- |
| 1 | [Wrong object](#wrong-object) | another cube went into the box (`sort`) |
| 2 | [Collision](#collision) | the arm or the cube touched the obstacle for at least 3 control steps |
| 3 | [Jitter](#jitter) | RMS joint jerk ≥ 40,000 deg/s³ (not checked under `action_noise`) |
| 4 | [Unstable grasp](#unstable-grasp) | the held object was dropped in the air two or more times |
| 5 | [Dropped in transport](#dropped-in-transport) | it was dropped in the air once |
| 6 | [Not released](#not-released) | the object reached the goal and the gripper never let go of it |
| 7 | [Misplaced](#misplaced) | the object was carried, pushed or reached, but did not end at the goal |
| 8 | [Missed grasp](#missed-grasp) | after reaching the object the jaws closed on nothing |
| 9 | [Hesitation](#timeout-hesitation) | time ran out and the arm had been still for the final stretch |
| 10 | [Unstable grasp](#unstable-grasp) | the object was grasped but never carried |
| 11 | [Missed grasp](#missed-grasp) | the gripper reached the object but never closed on it |
| 12 | [Never reached](#never-reached) | the episode never entered the task's first stage |

The thresholds were measured on the scripted experts and on deliberately broken versions of them (frozen,
shaking, never closing the gripper); [ADR-035](../DECISIONS.md#adr-035-the-failure-taxonomy-is-an-ordered-rule-list-over-a-per-step-trace-and-every-episode-is-filmed) records the measurements, and the tests in
`packages/benchtop-grade/tests/test_taxonomy_episodes.py` rerun those broken experts in MuJoCo.

!!! question "Predict"

    A policy reaches the cube, closes the gripper a little early, grabs nothing, and then stands still until time
    runs out. Is that a missed grasp or a hesitation? Check your answer against rules 8 and 9.

In code, [`classify`](../reference/api/benchtop_grade.md#benchtop_grade.taxonomy.classify) returns the category
with one sentence of evidence, and the suite runner stores the category in each episode record and the counts in
`taxonomy_counts`:

```python
from benchtop_grade.adapters import CallableAdapter, hold_position
from benchtop_grade.models import Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import EnvConfig

runner = SuiteRunner("p3-2026", env_config=EnvConfig(cameras=()), workers=1, progress=False)
run = runner.run(
    Suite(id="still", task="reach", split="train", episodes=2),
    CallableAdapter.from_callable(hold_position, ref="hold"),
)
print(run.result.taxonomy_counts)  # {'timeout_hesitation': 2}: a policy that never moves
```

## The categories

### Never reached { #never-reached }

The episode never entered the task's first stage: the gripper tip never came within reach of the cube (for
`reach`, never entered the target sphere; for `push`, never touched the cube).

- **Typical causes**: the policy cannot locate the object (wrong camera, a lighting or camera-pose shift it has
  not seen), or it moves to where objects usually are instead of where this one is.
- **Fixes**: check that the observation the policy sees matches training (camera names, image size); add
  demonstrations that cover the whole workspace; train with visual perturbations.

### Missed grasp { #missed-grasp }

The gripper reached the object but never held it. The evidence sentence says which kind: the jaws **closed on
nothing** (a grasp was tried and missed, rule 8), or the gripper **never closed** while the arm kept moving
(rule 11).

- **Typical causes**: closing too early or too high; approaching from an angle the demonstrations never show;
  the object is a few millimetres from where the policy thinks it is.
- **Fixes**: more demonstrations of the final approach; slow the approach in the demonstrations so the policy
  sees more frames near the grasp; check the wrist camera is in the observation.

### Dropped in transport { #dropped-in-transport }

The object was grasped and then fell once, in the air, away from the goal.

- **Typical causes**: a fast or jerky carry; gripper targets that drift open during transport; a heavier or more
  slippery object (`object_mass`, `friction` perturbations).
- **Fixes**: demonstrations with a firm, steady grip; smoother action targets (action chunking; temporal
  ensembling smooths further but can trade
  jitter for hesitation, see [action chunking](action-chunking.md)); train with mass and friction
  perturbations.

### Misplaced { #misplaced }

The object was carried (or pushed, or for `reach` the tip got to the target), but the episode ended with it
away from the goal. The evidence gives the final distance, e.g. “ending 8.4 cm from the goal”.

- **Typical causes**: letting go too early or in the wrong place; overshooting a push; the cube rolled or tipped
  after release; for `reach`, passing through the target without holding still in it.
- **Fixes**: demonstrations that pause above the goal before releasing; more data near the goal; check the
  goal is visible to the policy's cameras.

### Not released { #not-released }

The object got to the goal (for `pick_place` and `stack`, the stage before `release`; otherwise within the
box, the goal circle or the stacking tolerance), but the gripper was still closed on it when time ran out. An
object still held far from the goal is [misplaced](#misplaced) instead.

- **Typical causes**: the policy learned to carry but not to open (too few frames of the release in the data);
  a gripper action that never reaches “open” because of normalisation.
- **Fixes**: make sure demonstrations open the gripper fully and hold it open for a moment; check the gripper's
  normalisation statistics (0 is closed, 100 is open).

### Wrong object { #wrong-object }

`sort` only: a cube other than the one named in the instruction went into the box.

- **Typical causes**: the policy ignores the language instruction and always picks the same colour; colours look
  alike under a lighting or texture perturbation.
- **Fixes**: balanced demonstrations across instructions; check the instruction reaches the policy (the
  `task` field); evaluate per colour to see which ones are confused.

### Collision { #collision }

`obstacle_place`: the arm or the carried cube touched the wall for at least three control steps (0.1 s at
30 fps). A single-step graze is contact noise and does not count. Contact forces on the table and the cube are
not used: an ordinary firm grip already pushes about 150 N, so force alone cannot tell a grip from a crash.

- **Typical causes**: a straight-line path through the wall; cutting the corner around it.
- **Fixes**: demonstrations that go around with clearance on both sides; check the policy sees the wall.

### Hesitation { #timeout-hesitation }

Time ran out and, for the final stretch (the last quarter of the episode, and at least one second), no joint's
half-second average moved by 3° or more, and neither did the gripper's. The policy stopped deciding: it hovers over
the cube, or never starts.

- **Typical causes**: the observation looks unlike anything in training, so the policy outputs “stay here”;
  a policy that copies its current position; a stuck action queue.
- **Fixes**: check inputs and normalisation first (a constant action often means a constant input); add
  demonstrations from the states where it stalls; train longer.

### Jitter { #jitter }

The arm shook: the root-mean-square joint jerk (how fast the acceleration changes) was at least
40,000 deg/s³. Smooth expert motions measure below about 15,000; a policy that alternates its targets every step
measures around 110,000. This rule is skipped in `action_noise` suites, because the injected noise alone gives
every policy, even a successful expert, about 50,000.

- **Typical causes**: predicting one action at a time with high variance; switching between action chunks
  without smoothing; a learning rate or noise level that is too high.
- **Fixes**: action chunking with temporal ensembling; lower sampling temperature or noise; filter targets.

### Unstable grasp { #unstable-grasp }

The object was held but the grasp did not last: it was dropped in the air two or more times, it slipped out
before it could be carried, or (`pick_lift`) it was lifted but could not be kept up for the hold time.

- **Typical causes**: grasping off-centre or by a corner; a gripper target that is only just closed; a heavier
  or slicker object.
- **Fixes**: demonstrations that centre the jaws on the cube and close firmly; train with `object_mass` and
  `friction` perturbations.

## Videos of failures

Run with videos on, the grader films every episode from the `front` camera and keeps the failures and about one
success in ten (the same ones on every run, whatever the number of workers). Each kept episode has an MP4, a GIF
thumbnail that plays once in at most 4.8 seconds and stops on the outcome, and a still poster frame; the report's
failure gallery shows them next to the category and its evidence.

```python
from pathlib import Path

from benchtop_grade.video import VideoOptions, VideoPlan

videos = VideoPlan(Path("runs/p3"), options=VideoOptions(camera="front", success_fraction=0.1))
run = runner.run(suite, adapter, videos=videos)  # episode.video == "artifacts/videos/<suite>/seed-<n>.mp4"
```

Filming renders one image per control step, so set `MUJOCO_GL=egl` (or `osmesa` without a GPU) and expect a
suite to take noticeably longer on a machine without a graphics card.

## Where it is used

- [P1 chapter 7](../projects/p1_kinematics/07-when-the-expert-breaks.md): why a scripted expert fails under
  perturbations.
- [P3 chapter 3](../projects/p3_first_policy/03-grade-and-read-the-report.md): reading the failure gallery of
  your first policy's report card.
- The [grading guide](../guides/grading.md#read-the-report-card) and
  [real evaluation](../reference/real-eval.md), which reuse the same categories.
