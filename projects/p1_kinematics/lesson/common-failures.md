---
title: "P1 · Common failures"
description: What goes wrong in P1 (forward kinematics off by centimetres, an all-zero Jacobian, IK that stalls at joint limits, a grader that cannot import your expert, grasps that miss) and how to recognise and fix each.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. Entries marked *measured* come from the
lesson's own programs and grading runs; those marked *seen while writing this lesson* happened on the
reference machine; those marked *expected* follow from how the pieces work but have not been recorded yet.
{ .lead }

## FK is off by about 10&nbsp;cm { #fk-is-off-by-about-10-cm }

*Measured* (chapter&nbsp;2). `fk_max_error_mm` is about 98.9, and the error is nearly the same at every pose.

**Cause.** Your chain stops at the gripper body's origin and leaves out the TCP site's fixed offset
(`model.site_pos` and `model.site_quat` of `gripperframe`), which is 98.9&nbsp;mm long.

**Fix.** After the five links, multiply by the site's own transform and take the position from that product.

## FK is off by tens of centimetres { #fk-is-off-by-tens-of-centimetres }

*Measured* (chapter&nbsp;2). Errors of 37&nbsp;cm typical and up to 82&nbsp;cm, with positions that look random.

**Cause.** Degrees passed where radians are expected: `np.cos(60)` treats 60 as radians, almost ten turns.

**Fix.** Convert once, at the top of `fk()`: `q = np.radians(q_deg)`. Check that nothing downstream converts
again. A test that `fk([0, 0, 0, 0, 0])` gives (391.4, −1.0, 246.3)&nbsp;mm and `fk([90, 0, 0, 0, 0])`
gives (37.9, −352.5, 246.3)&nbsp;mm catches both this bug and a wrong sign on the pan joint.

## FK is off by centimetres, differently at every pose { #fk-is-off-by-centimetres-differently-at-every-pose }

*Measured* (chapter&nbsp;2). Swapping `shoulder_lift` and `elbow_flex` gives errors of 12&nbsp;cm typical and up to
23&nbsp;cm.

**Cause.** Right pieces, wrong combination: joints out of order, a rotation applied before its link's
offset instead of after, a quaternion read as `x y z w` instead of MuJoCo's `w x y z`, or a transpose.

**Fix.** Check one link at a time against MuJoCo, as `first_link.py` does: compare each body's position
(`data.xpos`) and rotation (`data.xmat`) with your running product after that body. The first body that
disagrees is where the bug is.

## `mj_jacSite` returns all zeros { #mj-jacsite-returns-all-zeros }

*Seen while writing this lesson.* The Jacobian from MuJoCo is a matrix of zeros, so every singular value
is 0 and the condition number is `nan` (with a `RuntimeWarning: invalid value encountered in scalar divide`).

**Cause.** `mj_kinematics` computes positions and orientations, but not the joint axes in world
coordinates that `mj_jacSite` reads.

**Fix.** Call `mujoco.mj_comPos(model, data)` after `mj_kinematics` and before `mj_jacSite`, as
`jacobian.py` does (or call `mujoco.mj_forward`, which does both and more).

## IK reaches most targets but misses some by centimetres { #ik-reaches-most-targets-but-misses-some-by-centimetres }

*Measured* (chapter&nbsp;4). The median error is tiny but `ik_within_1cm` is about 0.88, below the 0.95 bar.

**Cause.** No restarts. A single damped least-squares solve from the home pose stalls short of the tolerance
on about one target in eight (26 of 200).

**Fix.** When a solve ends above the tolerance, restart from random angles inside the limits (drawn from a
seeded `numpy.random.Generator`) and keep the best result.

## IK jumps wildly near a stretched arm { #ik-jumps-wildly-near-a-stretched-arm }

*Expected* (chapter&nbsp;3's condition number of 225 at the stretched pose). The solver's steps grow huge or the angles swing from limit to limit when the target is near the edge of the
workspace.

**Cause.** No damping ($\lambda = 0$, the plain pseudo-inverse). Near a singularity (chapter&nbsp;3, the
straight elbow) a singular value is almost zero and the step divides by it.

**Fix.** Use the damped step with $\lambda$ around 0.01–0.05, and cap each step's joint change (the
starter's `MAX_STEP_DEG = 15`).

## `No module named 'p1'` { #no-module-named-p1 }

*Seen while writing this lesson.*

```text
✕ Could not import 'p1.expert:PickLiftFSM': No module named 'p1'.
  Cause: The module is not installed, or the name is misspelled.
  Next: Check it with: python -c "import p1.expert".
```

**Cause.** The grader imports your expert by name, and Python only looks in its own path, which does not
include `starter/`.

**Fix.** Put `PYTHONPATH=starter` in front of the command, from the project folder:
`PYTHONPATH=starter uv run benchtop grade rubric.yaml -p p1.expert:PickLiftFSM`.

## `ExpertAdapter was built for task 'PickLiftFSM'` { #expertadapter-was-built-for-task }

*Seen while writing this lesson.*

```text
✕ ExpertAdapter was built for task 'PickLiftFSM' but the suite runs 'pick_lift'.
```

**Cause.** The policy was given as `-p expert:PickLiftFSM`. A policy that starts with `expert` means
Benchtop Lab's *built-in* expert (`expert:<task>`), so the grader read `PickLiftFSM` as a task name.

**Fix.** Name your expert by its module path, `-p p1.expert:PickLiftFSM`. Never call your own module
`expert.py` at the top of the import path.

## Results change with the number of workers { #results-change-with-the-number-of-workers }

*Expected.* The same expert scores differently with `--workers 1` and the default, or a seed succeeds alone and fails in
a full run.

**Cause.** State left over from the previous episode. One `PickLiftFSM` object plays every episode a worker
runs, so a state, a timer, a retry count or a cached plan that `reset` does not clear leaks into the next
seed.

**Fix.** In `reset(obs, info)`, set every attribute that `act` changes back to its starting value. A quick
test: run seeds 0, 1, 2 in that order and in reverse, and compare the actions of seed 1.

## The gripper barely opens { #the-gripper-barely-opens }

*Expected.* The jaws stay almost shut when your expert means them to be open.

**Cause.** A gripper command in the wrong units: 1.0 meant as "fully open" on a 0–1 scale, or an angle in
radians. The gripper takes 0 (closed) to 100 (open), so 1.0 is closed to within 1&nbsp;%.

**Fix.** Send 0–100. Benchtop Lab's built-in expert approaches with 50, half open.

## The arm knocks the cube away { #the-arm-knocks-the-cube-away }

*Expected.* The arm sweeps through the cube on its way down, or the cube shoots off at the first step of a state.

**Cause.** The state sends its final joint target at once. The servo moves as fast as it can, and the path
between two joint poses is not a straight line for the gripper.

**Fix.** Interpolate the joint targets over 30–45 steps (minimum-jerk or linear), and approach from directly
above: first to a pre-grasp pose 6&nbsp;cm over the cube, then straight down.

## The wrist flips over on the way down { #the-wrist-flips-over-on-the-way-down }

*Expected* (chapter&nbsp;5). The gripper rolls half a turn, or the wrist swings through a large angle, between
the pre-grasp pose and the grasp, and the jaws arrive late or knock the cube.

**Cause.** The pre-grasp and the grasp were solved from different starts and landed on different branches:
the same TCP pose can be reached with the wrist one way up or the other.

**Fix.** Solve the grasp from all zeros (the middle of the limits), then solve the pre-grasp and the lift
starting from the grasp solution, so all three poses lie on one branch. Print the three solutions: their
`wrist_flex` and `wrist_roll` should differ by a few degrees, not by tens.

## The jaws close along the cube's diagonal { #the-jaws-close-along-the-cubes-diagonal }

*Expected* (chapter&nbsp;5). The jaws touch the cube's corners and push it aside instead of pinching two faces.

**Cause.** The jaw heading is off by 45°, or by the cube's yaw with the wrong sign: the yaw was read from the
quaternion incorrectly, or the jaw axis was aligned with an edge instead of a face normal.

**Fix.** Recompute the yaw as $2 \operatorname{atan2}(z, w)$ from `environment_state` (chapter&nbsp;5's
80° example is a check), take it modulo 90°, and print your solved TCP frame's *z* column next to the face
normal you asked for: they should agree within a few degrees.

## The state machine never leaves Close { #the-state-machine-never-leaves-close }

*Expected* (chapter&nbsp;5). Episodes time out with the gripper shut on the cube and the arm still at the
grasp pose.

**Cause.** The "settled" test is too strict: under action noise the gripper reading keeps moving by a little
every step, so a test that waits for it to stop entirely never fires.

**Fix.** Call it settled when it changes by less than about half a unit a step for a few steps, and give
Close a timeout (the built-in expert spends 25 steps closing and squeezing) after which it decides from the
reading as it is.

## Grasps miss under action noise { #grasps-miss-under-action-noise }

*Measured* (chapter&nbsp;7). The built-in expert misses 7, 15 and 40 grasps in 100 at noise severities 1, 2
and 3.

**Cause.** An open-loop plan closes the jaws on schedule; noise of about a degree can move the TCP by a few
millimetres (an estimate, chapter&nbsp;7), and nothing checks before or after closing.

**Fix.** Check that the TCP is at the grasp point before closing, and read the gripper after closing: near
0 means you missed, so open and try again. Then measure whether it helped with the noise suites of
`practice.yaml`, on validation seeds, not with the graded `noise` suite.
