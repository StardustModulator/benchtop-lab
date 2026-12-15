---
title: "P0 · 2. Meet the SO-101"
description: The SO-101's six joints, their order and units, the "new calibration" zero, the gripper's 0–100 scale, and what the simulated arm observes and accepts at every step.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 2 of 7
{ .eyebrow }

# Meet the SO-101

The SO-101 is a low-cost, open-source robot arm designed for learning: six small servo motors in a 3D-printed
body. Every project in Benchtop Lab uses a simulated copy of it, built to match the real arm's numbers so
that what you learn here carries over.
{ .lead }

## Six joints in a chain

A **joint** is a place where the arm bends or turns, driven by one motor. The SO-101 has five arm joints and a
gripper, always listed in this order:

```mermaid
flowchart TB
  accTitle: The SO-101's six joints in order
  accDescr: From the base: 0 shoulder_pan turns the arm left and right, 1 shoulder_lift raises the upper arm, 2 elbow_flex bends the elbow, 3 wrist_flex tilts the hand, 4 wrist_roll rolls the hand, 5 gripper opens and closes.
  B[Base] --> P["0 · shoulder_pan<br/>turns left–right"]
  P --> L["1 · shoulder_lift<br/>raises the upper arm"]
  L --> E["2 · elbow_flex<br/>bends the elbow"]
  E --> W["3 · wrist_flex<br/>tilts the hand"]
  W --> R["4 · wrist_roll<br/>rolls the hand"]
  R --> G["5 · gripper<br/>opens and closes"]
```

Each joint's position is named `<joint>.pos`, for example `elbow_flex.pos`. Every array of six numbers you
meet (a state, an action, a column of a dataset) uses this order, so index 3 is always the wrist flex.

## Units, and where zero is

- **Arm joints are in degrees.** Zero is the **middle of the joint's range**. LeRobot calls this the *new
  calibration*: when a real SO-101 is calibrated, each motor's raw encoder count is mapped so that the centre
  of its travel reads 0°, whatever the motor's own counter says. A reading of 0 is never an end stop.
- **The gripper is a percentage of its opening**: 0 is closed and 100 is fully open. It is not an angle.

A **calibration** is that mapping from a motor's raw counts to these units. Two arms calibrated the same way
report the same numbers for the same pose, which is what lets a dataset recorded on one arm train a policy for
another (and lets the simulator stand in for both).

## What the arm observes and accepts

The simulated arm is an **environment**: `env.reset(seed=…)` starts an **episode** (one attempt at the task,
from the start until success or the time limit) and returns `(observation, info)`; `env.step(action)` moves
it on by one step. At every **step**, 1/30 of a second, the simulation hands a policy an **observation** and takes back an
**action**:

- the observation holds `agent_pos`, the six current joint positions; `pixels`, one image per camera (`front`
  and `wrist`); and, optionally, `environment_state`, the simulator's own numbers about the objects;
- the action is six **absolute joint position targets**: where each joint should go, in the same order and
  units. It is not a velocity, and not a change from the current position.

The [observation–action contract](../../concepts/observation-action-contract.md) primer has the full table.

!!! question "Predict"

    The `reach` task starts each episode near a fixed **home pose**: `(0, −60, 60, 35, 0, 30)`. Will the
    first observation's `agent_pos` equal it exactly? What shape and type do you expect a camera image to be?

**Run.** Save this as `outputs/first_look.py` and run it:

```python
from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
from benchtop_sim.so101 import HOME, JOINT_NAMES

env = BenchtopEnv(ReachTask(), EnvConfig(environment_state=True))
obs, info = env.reset(seed=0)
print("joints:     ", JOINT_NAMES)
print("home pose:  ", HOME)
print("agent_pos:  ", obs["agent_pos"].round(1), obs["agent_pos"].dtype)
print("env state:  ", obs["environment_state"].round(3))
for camera, image in obs["pixels"].items():
    print(f"{camera:<12}", image.shape, image.dtype)
print("action low: ", env.action_space.low.round(1))
print("action high:", env.action_space.high.round(1))
print("info:       ", {key: info[key] for key in ("is_success", "stage")})
env.close()
```

```bash
MUJOCO_GL=egl uv run python outputs/first_look.py
```

<!-- benchtop:output reference/first_look.txt -->
```text
joints:      ('shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', 'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos')
home pose:   (0.0, -60.0, 60.0, 35.0, 0.0, 30.0)
agent_pos:   [  1.1 -61.5  60.7  34.5   1.9  31.6] float32
env state:   [ 0.242 -0.082  0.045  1.     0.     0.     0.   ]
front        (128, 128, 3) uint8
wrist        (128, 128, 3) uint8
action low:  [-110.  -100.   -96.8  -95.  -157.2    0. ]
action high: [110.  100.   96.8  95.  162.8 100. ]
info:        {'is_success': False, 'stage': ''}
```

`MUJOCO_GL=egl` picks the offscreen renderer (chapter 1's rule: on macOS, leave it out).

**Explain.**

- `agent_pos` is close to home but not equal: each episode starts from a small random offset, drawn from the
  seed, so a policy cannot memorise one starting pose. The same seed always gives the same offset.
- Each image is height × width × 3 colour channels of 8-bit integers (`uint8`, 0–255), 128 × 128 pixels.
- The action limits are the joints' ranges in degrees, centred on zero (the wrist roll's range is slightly
  off-centre), and 0–100 for the gripper.
- For `reach`, the seven environment-state numbers are the red target's position in metres (x forward,
  y left, z up from the arm's base) and its orientation as a quaternion (a standard way to store a 3D rotation in four numbers; `1, 0, 0, 0`
  means no rotation).
- `info["is_success"]` is reported at every step. An episode ends on the **first** step where the task's
  success condition holds; for `reach`, the gripper tip has stayed within 2&nbsp;cm of the target's centre for
  0.5&nbsp;s.

**Answer now:** quiz questions 1–4 are about this chapter. Next:
[How LeRobot sees a robot](03-how-lerobot-sees-a-robot.md).
