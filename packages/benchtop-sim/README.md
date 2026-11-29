<!-- SPDX-FileCopyrightText: 2026 Benchtop Lab contributors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# benchtop-sim

MuJoCo tasks, scenes, success checks, perturbations and scripted experts for the SO-101 arm.

Part of [Benchtop Lab](https://github.com/StardustModulator/benchtop-lab). Import name: `benchtop_sim`.
This package is released together with the other Benchtop Lab packages under one shared version.

Code is licensed under Apache-2.0.

## What is here so far

```python
import mujoco
from benchtop_sim import ObjectSpec, SceneSpec, lerobot_to_ctrl

cube = ObjectSpec("cube", "box", (0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.015))
model = SceneSpec(objects=(cube,)).build()  # SO-101 on a table, cameras "front" and "wrist"
data = mujoco.MjData(model)
data.ctrl[:] = lerobot_to_ctrl([0, -60, 60, 35, 0, 30])  # degrees, gripper 0 (closed) to 100 (open)
mujoco.mj_step(model, data, nstep=200)
```

- `benchtop_sim.so101`: joint order, `<joint>.pos` names and the joint limits table.
- `benchtop_sim.units`: the one conversion between LeRobot units and MuJoCo actuator targets.
- `benchtop_sim.scene` and `benchtop_sim.builder`: scene description dataclasses and the `mujoco.MjSpec` builder.

The world origin is on the table top (`z = 0` is the surface); the arm sits at the origin and reaches towards `+x`.

## The environment

`BenchtopEnv` runs one task as a Gymnasium environment that follows LeRobot's env contract. Real tasks
arrive from S07 (`reach` first); `benchtop_sim.testing.ProbeTask` is a tiny stand-in for tests.

```python
import numpy as np
from benchtop_sim import BenchtopEnv, EnvConfig
from benchtop_sim.testing import ProbeTask

env = BenchtopEnv(ProbeTask(), EnvConfig(cameras=("front", "wrist"), image_size=(128, 128)))
obs, info = env.reset(seed=0)  # obs: pixels {front, wrist} (HWC uint8), agent_pos float32[6]
obs, reward, terminated, truncated, info = env.step(np.array([0, -60, 60, 35, 0, 100], np.float32))
info  # {"is_success": False, "stage": "", "metrics": {"gripper_opening": 37.1, "success": 0.0, "stage_reached": 0.0}}
env.close()
```

| Item | Value |
| --- | --- |
| Action | `Box(6,)` `float32`: absolute joint targets in LeRobot units (degrees; gripper 0 to 100), clipped to the joint limits |
| Observation | `pixels` (one `(H, W, 3)` `uint8` image per configured camera), `agent_pos` (`float32[6]`), optional `environment_state` (`float32[7·k]`, pose of each movable object) |
| Timing | 30 control steps per second; `substeps = round(1 / (fps · dt))` physics steps with `dt` adjusted so they last exactly `1 / fps` (7 × 1/210 s at 30 fps; ADR-012) |
| Episode end | `terminated` on the first step the task's success condition holds; `truncated` at `_max_episode_steps` |
| `info` | `is_success`, `stage` (furthest stage, `""` before the first) and `metrics` (`{name: float}`) on every reset and step |
| LeRobot attributes | `task` (task name), `task_description` (episode instruction), `_max_episode_steps`, `LEROBOT_SIM`, `metadata["render_fps"]` |
| Randomness | `RngStreams`: one `PCG64` generator per concern (`objects`, `joints`, `camera`, `perturbation`, `language`) spawned from `SeedSequence(seed)`; `reset(seed=s)` always gives the same episode, and an unseeded `reset()` records its drawn seed in `env.episode_seed` |
| Rendering | The OpenGL context is created on the first rendered observation, so an env can be built in one process and used in another; `cameras=()` gives a state-only env that never touches OpenGL |

Nominal randomization in the base environment: initial joints within ±3 (degrees, or percent for the gripper)
of the task's start pose and every scene camera's position within ±1 cm per axis. Both are `EnvConfig` options.

## Third-party model

`src/benchtop_sim/assets/robotstudio_so101/` is an unmodified copy of the SO-101 model from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
(Apache-2.0, derived from TheRobotStudio's SO-ARM100). Its `LICENSE` and our `UPSTREAM.md` (pinned commit,
derivation, checksums) are in that directory.
