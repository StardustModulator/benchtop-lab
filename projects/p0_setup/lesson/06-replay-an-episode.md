---
title: "P0 · 6. Replay an episode with LeRobot"
description: Replay a recorded episode on LeRobot's simulated SO-101 with lerobot-replay, and see why replaying the actions does not replay the outcome.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 6 of 7
{ .eyebrow }

# Replay an episode with LeRobot

`lerobot-replay` reads one episode's actions from a dataset and sends them, one per frame, to a robot. On a
real SO-101 it is how you check a recording before training on it. Here you point it at the simulated arm,
using LeRobot's own command, not a Benchtop one.
{ .lead }

## The command

The flags say which robot (`sim`, built from the `reach` task you exported in chapter 3), which dataset and
which episode:

```bash
MUJOCO_GL=egl uv run lerobot-replay \
  --robot.type=sim --robot.env.type=envhub \
  --robot.env.hub_path=./outputs/envhub/reach --robot.env.trust_remote_code=true \
  --robot.env.make_env_kwargs='{"image_size": [128, 128]}' \
  --dataset.repo_id=local/p0-reach --dataset.root=outputs/reach-teleop \
  --dataset.episode=0 --play_sounds=false 2>&1 | tee outputs/replay.log
```

- `--robot.env.trust_remote_code=true` lets LeRobot run the exported `env.py`. Only pass it for code you
  trust: here, the folder you exported yourself.
- `make_env_kwargs` renders 128 × 128 images, the dataset's size. Replay records nothing, so a smaller size
  would also do.
- `--play_sounds=false` turns off LeRobot's spoken announcements.
- `2>&1 | tee outputs/replay.log` shows LeRobot's log and saves it for the hand-in.

!!! question "Predict"

    Episode 0 reached and held the target in 92&nbsp;frames when you recorded it. Replayed, the arm receives
    exactly the same 92 actions. Will it reach the target again?

**Run.** The interesting lines of the log (LeRobot prints a lot more):

<!-- benchtop:output reference/replay.log -->
```text
INFO ... envhub.py:302 EnvHub reach declares ['action_names', 'control_mode', 'fps', 'robot_type', 'semantics', 'state_names'] in LEROBOT_SIM
INFO ... utils.py:151 Replaying episode
WARNING ... le_timer.py:407 Control loop is running slower (3.8 Hz) than the target FPS (30 Hz). Robot control might be unstable. ...
INFO ... le_timer.py:617 Cadence summary — whole run · target 30 Hz (33.3 ms budget per tick): 92 ticks, 91 judged
  effective cadence: 3.58 Hz over 25.4 s measured
  ticks over the 33.3 ms work budget: 91/91 (100.0%) — work mean 278.6 ms, worst 376.1 ms
    send        mean 278.29 ms · worst 375.73 ms ·  99.9% of work · 92 calls
```

**Explain.** Two things happened.

1. **All 92 actions were sent.** When a simulated episode ends (success or time limit), LeRobot logs "Sim episode ended at
   frame …" and stops early. That line is missing: the arm traced the recorded motion to the end but did not
   hold the target. When the sim robot connects, it starts a *new* episode without your seed, so the red
   sphere is somewhere else, and replay never adapts to the scene: it is **open loop**, sending the recorded
   actions whatever the observations say. Replaying actions replays a motion, not an outcome. A policy exists
   to close that loop, choosing each action from what it currently sees.
2. **It ran at about 3.6&nbsp;steps per second, not 30.** Each `send` advances the physics one step and draws
   both cameras. On this computer, which has no GPU, a step took 0.1&nbsp;ms without cameras and about
   280&nbsp;ms with both (285&nbsp;ms in the separate run below, 279&nbsp;ms a send in this log): the drawing is
   nearly all of it. LeRobot warns at every slow step because on a real arm a late action is a jerky motion.
   A simulation simply waits for each step, so the motion is the same, only slower to watch.

To check the first point yourself, search the log; on the reference run this prints nothing:

```bash
grep "Sim episode ended" outputs/replay.log
```

??? example "How the step times were measured"

    Save as `outputs/step_time.py` and run `MUJOCO_GL=egl uv run python outputs/step_time.py`:

    ```python
    import time

    from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask

    for cams in ((), ("front", "wrist")):
        env = BenchtopEnv(ReachTask(), EnvConfig(cameras=cams))
        obs, _ = env.reset(seed=0)
        start = time.perf_counter()
        for _ in range(30):
            env.step(obs["agent_pos"])
        print(cams, f"{(time.perf_counter() - start) / 30 * 1000:.1f} ms/step")
        env.close()
    ```

    <!-- benchtop:output reference/step_time.txt -->
    ```text
    () 0.1 ms/step
    ('front', 'wrist') 285.1 ms/step
    ```

If, by chance, the new target lands where episode 0's did, your replay may end early with a success; a
different scene each run is exactly the point.

**Keep:** `outputs/replay.log`. **Answer now:** quiz question 10. Next:
[Quiz and hand-in](07-quiz-and-hand-in.md).
