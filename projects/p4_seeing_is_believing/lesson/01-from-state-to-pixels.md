---
title: "P4 · 1. From state to pixels"
description: What changes when a policy loses the object poses and has to use cameras instead; the front and wrist views of pick_place; recording a small vision dataset and removing the poses from it with lerobot-edit-dataset.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Chapter 1
{ .eyebrow }

# From state to pixels

A policy is only as good as what it is allowed to observe. This chapter takes away the one input that made
P3 easy, the exact pose of the cube, and replaces it with two cameras.
{ .lead }

## What the policy loses

In P3 every observation carried `observation.environment_state`: 14&nbsp;numbers giving the position (in
metres) and orientation (as a quaternion) of the cube and of the box. A policy reading them never has to
*find* the cube; it is told where it is, to the millimetre, on every frame.

A real robot has no such sensor. What it has are cameras. So in P4 the policy observes:

| Feature | Shape | What it is |
| --- | --- | --- |
| `observation.state` | 6 float32 | the arm's joint positions, degrees (gripper 0–100) |
| `observation.images.front` | 128 × 128 × 3 uint8 | a fixed camera looking at the arm and the table |
| `observation.images.wrist` | 128 × 128 × 3 uint8 | a camera on the gripper, looking past the jaws |

and the rubric's `policy_inputs: [state, front, wrist]` enforces it: a checkpoint that reads
`observation.environment_state` is refused before a single exam episode runs.

<figure markdown>
  ![Four camera images in a two-by-two grid. Top row, the front camera: the yellow arm folded at its start pose beside a small orange cube and a dark box; then the arm reaching over the cube. Bottom row, the wrist camera: at the start it sees only a corner of the table and the edge of the box; over the cube, the cube spans about a quarter of the image's width between the gripper's jaw and the table.](figures/cameras.png){ width="520" }
  <figcaption>The two cameras of one <code>pick_place</code> episode (seed&nbsp;7), at its first frame (left) and
  1.8&nbsp;s later, when the scripted expert has reached the cube (right). Top: <code>front</code>; bottom:
  <code>wrist</code>. Each image is the policy's own 128&nbsp;×&nbsp;128&nbsp;pixels, enlarged twice by
  repeating pixels.</figcaption>
</figure>

Look at the two rows before reading on. From the front camera the cube is about 8&nbsp;pixels across (count
them in the figure: each policy pixel is a 2&nbsp;×&nbsp;2 block there): enough to say roughly where it is, not
enough to place a gripper on it to the millimetre. From the wrist camera, once the gripper is near, the same
cube is about 30&nbsp;pixels across and the jaw is in view beside it; at the start, the wrist camera does not
see the cube at all. The two cameras
answer different questions: *where is the cube on the table?* and *am I lined up with it right now?*

## Record a small vision dataset

The scripted expert from P1 still records the demonstrations: it reads the object poses (it is allowed to;
it is the teacher, not the student) while the dataset stores the two camera streams as well. Recording ten
episodes is enough to look at; chapter&nbsp;4 records 200 on the GPU machine.

!!! question "Predict"

    The expert keeps only successful episodes. With 1&nbsp;degree of action noise (P3's trick for teaching a
    policy to recover), how many seeds do you think it tries to keep ten? And how much slower is a step with
    two cameras than without (P0 measured both)?

**Run.**

```bash
uv run benchtop demo pick_place --episodes 10 --cameras front,wrist --height 128 --width 128 \
  --noise 1 --max-attempts 30 --out outputs/recorded --repo-id local/p4_act_vision
```

<!-- benchtop:output reference/demo.txt -->
```text
benchtop demo · pick_place
  Dataset   ... (local/p4_act_vision)
  Episodes  10 · successful episodes only
  Seeds     train 0–29, at most 30 tried
  Cameras   front, wrist · 128×128 px (height × width) · MP4 video
  Region    in_distribution
  seed      0  success       264 frames  saved  1/10
⋮
  seed      8  success       260 frames  saved  9/10
  seed      9  failure       450 frames  left out  9/10
  seed     10  success       260 frames  saved  10/10
✓ Saved 10 episodes (2,612 frames) to ...
  Seeds tried  11
  Successful   10 of the saved episodes
  Left out     1 timed out (this run: seeds 9) · 0 expert errors
```

**Explain.** Eleven seeds for ten keepers: the noisy expert failed one (seed&nbsp;9 ran out its 450&nbsp;steps,
15&nbsp;s), and the dataset leaves it out so the policy never imitates a failure. Each kept episode is about
260&nbsp;frames, 8.7&nbsp;s at 30&nbsp;fps. P0 measured a step at 0.1&nbsp;ms without cameras and
285&nbsp;ms with both on a machine without a GPU, so rendering, not physics, is almost all of the cost: these
3,062 steps need about 14&nbsp;minutes of rendering, and the 200 episodes of chapter&nbsp;4 several hours.
That is why chapter&nbsp;4 records in the notebook, unattended.

!!! warning "Do not copy the suggested training command"

    `benchtop demo` ends by suggesting a `lerobot-train` command (left out above) for the dataset it just
    wrote. That dataset still contains the object poses, so a policy trained on it would be refused by the P4
    grader. Train on the copy made next.

## Remove what the policy must not see

The recording still contains `observation.environment_state`, because the expert needed it. Before training,
make a copy without it, using LeRobot's own dataset editor:

!!! question "Predict"

    The copy drops one feature. Do the two videos have to be decoded and re-encoded, or only copied? And
    which statistics in `meta/stats.json` change?

**Run.**

```bash
uv run lerobot-edit-dataset --repo_id=local/p4_act_vision --root=outputs/recorded \
  --new_repo_id=local/p4_act_vision-train --new_root=outputs/train-set \
  --operation.type=remove_feature "--operation.feature_names=['observation.environment_state']"
```

<!-- benchtop:output reference/strip.txt -->
```text
INFO ... Removing features ['observation.environment_state'] from local/p4_act_vision
INFO ... Recalculating dataset statistics...
INFO ... Dataset saved to ...
INFO ... Remaining features: ['observation.state', 'observation.images.front', 'observation.images.wrist', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
```

**Explain.** The videos are copied, not re-encoded (LeRobot's progress bars, left out here, show them copied
in under a second), and the statistics are recalculated so that `stats.json` no longer describes a feature
the dataset lacks. Training on `outputs/train-set` cannot leak the object poses into the policy, and the
grader would refuse it if it did ([Common failures](common-failures.md#the-checkpoint-reads-object-poses)).

!!! note "Why not keep the poses and just ignore them?"

    Because a network ignores nothing it is given. If the poses are in the training batch, ACT will use them:
    they are a far easier cue than pixels. Then, at exam time, they are missing and the policy fails for a
    reason that has nothing to do with vision. Removing a feature from the data is the only reliable way to
    keep a policy from using it.

## You keep

`outputs/recorded/` and `outputs/train-set/`: a small vision dataset to inspect in the next two chapters (and
with P0's `benchtop data check`, if you like).
