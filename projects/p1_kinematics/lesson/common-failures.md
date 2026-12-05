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
reference machine.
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

**Cause.** No restarts. A single damped least-squares solve from the home pose stalls with a joint pressed
against its limit on about one target in eight.

**Fix.** When a solve ends above the tolerance, restart from random angles inside the limits (drawn from a
seeded `numpy.random.Generator`) and keep the best result.

## IK jumps wildly near a stretched arm { #ik-jumps-wildly-near-a-stretched-arm }

The solver's steps grow huge or the angles swing from limit to limit when the target is near the edge of the
workspace.

**Cause.** No damping ($\lambda = 0$, the plain pseudo-inverse). Near a singularity (chapter&nbsp;3, the
straight elbow) a singular value is almost zero and the step divides by it.

**Fix.** Use the damped step with $\lambda$ around 0.01–0.05, and cap each step's joint change (a few
degrees per iteration).

## `No module named 'p1'` { #no-module-named-p1 }

*Seen while writing this lesson.*

```text
✕ Could not import 'p1.expert:PickLiftFSM': No module named 'p1'.
  The module is not installed, or the name is misspelled.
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

The same expert scores differently with `--workers 1` and the default, or a seed succeeds alone and fails in
a full run.

**Cause.** State left over from the previous episode. One `PickLiftFSM` object plays every episode a worker
runs, so a state, a timer, a retry count or a cached plan that `reset` does not clear leaks into the next
seed.

**Fix.** In `reset(obs, info)`, set every attribute that `act` changes back to its starting value. A quick
test: run seeds 0, 1, 2 in that order and in reverse, and compare the actions of seed 1.

## The gripper barely opens { #the-gripper-barely-opens }

The jaws stay almost shut when your expert means them to be open.

**Cause.** A gripper command in the wrong units: 1.0 meant as "fully open" on a 0–1 scale, or an angle in
radians. The gripper takes 0 (closed) to 100 (open), so 1.0 is closed to within 1&nbsp;%.

**Fix.** Send 0–100. Benchtop Lab's built-in expert approaches with 50, half open.

## The arm knocks the cube away { #the-arm-knocks-the-cube-away }

The arm sweeps through the cube on its way down, or the cube shoots off at the first step of a state.

**Cause.** The state sends its final joint target at once. The servo moves as fast as it can, and the path
between two joint poses is not a straight line for the gripper.

**Fix.** Interpolate the joint targets over 30–45 steps (minimum-jerk or linear), and approach from directly
above: first to a pre-grasp pose 6&nbsp;cm over the cube, then straight down.

## Grasps miss under action noise { #grasps-miss-under-action-noise }

*Measured* (chapter&nbsp;7). The built-in expert misses 7, 15 and 40 grasps in 100 at noise severities 1, 2 and 3.

**Cause.** An open-loop plan closes the jaws on schedule; noise of about a degree moves the TCP by several
millimetres, and nothing checks before or after closing.

**Fix.** Check that the TCP is at the grasp point before closing, and read the gripper after closing: near
0 means you missed, so open and try again. Then measure whether it helped, with the `noise` suite.
