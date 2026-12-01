---
title: Benchtop and LeRobot's SO-101 Space
description: What Benchtop tasks share with LeRobot's official SO-101 MuJoCo Space, what differs, and the options that close the gap.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Benchtop and LeRobot's SO-101 Space

LeRobot publishes one official simulated SO-101 environment, the
[`lerobot/so101-tabletop-mujoco`](https://huggingface.co/spaces/lerobot/so101-tabletop-mujoco) EnvHub Space: the
arm on a table, four cubes and a box, and a single task, "Put all the cubes in the green box." Benchtop's tasks
follow its conventions, so a policy, a dataset or a LeRobot command moves between them unchanged. This page lists
what is the same, what differs, and the options that close each difference.
{ .lead }

The comparison was made against the Space's `env.py` at revision `4f09010` (last changed 19 November 2026,
Apache-2.0). A test, `test_official_space_conventions.py`, keeps `pick_place` in step with the values below,
and the LeRobot contract tests load every exported task through LeRobot's own `make_env`.

## What is the same

| Aspect | Both |
| --- | --- |
| `LEROBOT_SIM` | `{"fps": 30, "control_mode": "position", "semantics": "so101-joint-degrees-v1", "state_names": [...], "action_names": [...], "robot_type": "so_follower"}`, the same keys in the same order |
| Joints, in order | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`, each named `<joint>.pos` |
| Units | Degrees for the five arm joints (zero at mid-range); gripper 0 (closed) to 100 (open), linear over its actuator range |
| Control | Absolute joint position targets at 30 fps; a target past a joint's range is clipped to it |
| Step length | Exactly 1/30 s of simulated time: both run `round(1 / (30 * timestep))` physics steps and shorten the timestep to fit |
| Home pose | `(0, −60, 60, 35, 0, 30)` |
| Cameras | `front` and `wrist`, RGB, uint8, height × width × 3 |
| What LeRobot sees | `observation.images.front`, `observation.images.wrist`, `observation.state` (6 float32), `action` (6 float32) |
| Success | `info["is_success"]` on every step; the episode terminates on the first successful step |
| Entry point | `make_env(n_envs, use_async_envs, **kwargs)` returns `{task: {0: vector env}}` |
| SO-101 model | MuJoCo Menagerie's `robotstudio_so101`, with identical actuator and joint ranges |

## What differs, and what to do about it

Each difference is deliberate. Where it matters to you, one option makes Benchtop behave like the Space.

- **Task.** The Space has one: put all four cubes in the box. Benchtop has seven, from `reach` to
  `obstacle_place`; `pick_place` puts one cube into a box. Pick the task that fits your project.
- **Image size.** The Space renders 480 × 640; Benchtop 128 × 128, so CPU projects stay fast. To match:
  `{"image_size": [480, 640]}`.
- **Episode limit.** The Space allows 3600 steps (2 minutes); Benchtop sets one per task, 450 steps (15 s)
  for `pick_place`. To match: `{"episode_length": 3600}`.
- **Initial joints.** The Space starts within ± 2° of home; Benchtop within ± 3°. To match:
  `{"joint_noise": 2.0}`.
- **Action bounds.** The Space declares ± 360 for every joint; Benchtop declares each joint's own range. Both
  clip a target to the joint's range, so any action means the same in both. Nothing to set.
- **State bounds.** The Space declares ± 360; Benchtop leaves them open. Measured joints stay within
  their ranges, far inside ± 360. Nothing to set.
- **Reward.** The Space pays the fraction of cubes in the box; Benchtop pays 1 on the success step and 0
  otherwise. Use `is_success`, which means the same in both.
- **Extra `info`.** The Space adds `cubes_in_box`; Benchtop adds `metrics` and `stage` (each export's task
  card lists them). LeRobot reads only `is_success`. Nothing to set.
- **Object poses.** The Space does not observe them; Benchtop can, as `observation.environment_state`, off
  by default. Leave it off.
- **Task name in results.** The Space reports `so101_tabletop`; Benchtop the task's name, such as
  `pick_place`. Only `lerobot-eval`'s grouping uses it.

Pass the options as one JSON object (`--robot.env.make_env_kwargs` for the sim robot), for example:

```bash
lerobot-eval \
  --policy.path=<checkpoint>/pretrained_model \
  --env.type=envhub --env.hub_path=./envhub/pick_place --env.trust_remote_code=true \
  --env.make_env_kwargs='{"image_size": [480, 640], "episode_length": 3600, "joint_noise": 2.0}'
```

## Why it matters

A policy trained on demonstrations from the Space reads the same six joint names in the same units and sends
the same kind of target, so it runs on a Benchtop export without a conversion step, and the other way round.
A dataset recorded on either carries `robot_type=so_follower` and the same feature names. What does not carry
over is the task itself: a policy that learned to put four cubes in a box has not learned `obstacle_place`.
That is the point of a graded suite, and the cross-evaluation planned for the baselines uses exactly this
compatibility.

To export a task and run it with LeRobot's commands, see [Run Benchtop tasks with LeRobot](lerobot-commands.md).
