---
title: Teleoperate the arm
description: Drive the simulated SO-101 from the keyboard or a gamepad with benchtop teleop, record a LeRobotDataset v3, replay scripted key presses, and drive the simulation with a real SO-101 leader arm through LeRobot.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Teleoperate the arm

`benchtop teleop` lets you drive the simulated SO-101 yourself, from the keyboard (or a gamepad), and saves
what you do as a LeRobotDataset v3, the same format and layout as `benchtop demo`. If you own an SO-101
**leader arm**, it prints the LeRobot commands that let the leader drive the simulation instead.
{ .lead }

Three terms carry this page:

- **Teleoperation** is controlling a robot directly, step by step, rather than letting a policy or a script
  decide. Each control step (30 per second) the dataset stores what the arm sensed and the joint targets you
  caused (the **action**), exactly as for a scripted demonstration.
- **Cartesian control** means you move the gripper in space (forward, left, up) instead of turning joints one
  at a time. Benchtop turns each gripper move into joint targets with its own inverse kinematics (the maths
  that finds joint angles for a gripper pose). LeRobot 0.7’s own `keyboard` teleoperator sends raw key presses
  and `keyboard_ee` sends gripper moves, and neither is a joint target, so neither drives a joint-space SO-101
  simulation directly; `benchtop teleop` fills that gap.
- A **leader arm** is the hand-held SO-101 you move yourself; LeRobot reads its joints and sends them as
  absolute joint targets, which a Benchtop simulation takes as they are.

## Before you start

You need a source install of Benchtop Lab ([Install from source](../start/install.md)). Run the commands from
the repository root and prefix them with `uv run`. On a Linux machine without a working display (a server,
CI, WSL), set `MUJOCO_GL=egl` so MuJoCo can render the cameras offscreen; `benchtop doctor` checks this.

## Drive with the keyboard

```bash
uv run benchtop teleop reach
```

The command reads the keys of the terminal it runs in (keep that window focused) and, when a display is
available, opens MuJoCo’s viewer window so you can watch the arm. It records 5 episodes of `reach` into
`outputs/benchtop/teleop/reach`. Each episode starts **ready**: the scene is set for the next seed and nothing
moves until you press Enter. Then it **records** until the task succeeds, the 60 s limit runs out, or you end
or discard it.

| Keys | What they do |
| --- | --- |
| W / S or ↑ / ↓ | gripper forward / back (away from and towards the robot’s base) |
| A / D or ← / → | gripper left / right (as the robot sees it) |
| R / F | gripper up / down |
| T / G | tilt the tip down / up |
| Q / E | roll the wrist |
| O / C | open / close the gripper |
| H | back to the pose the episode started in |
| - / = | finer / coarser steps |
| Enter or Space | start an episode; end it early |
| Backspace or X | discard the episode |
| Esc | quit (saved episodes stay) |

One press moves the target by one step: 5 mm, 5° or 10 % of the gripper opening at the normal level, 2 mm /
2° / 5 % on the fine level and 10 mm / 10° / 20 % on the coarse one. Hold a key and your terminal repeats it.
The arm follows the target at up to 0.25 m/s, so a burst of presses becomes a smooth move rather than a jump,
and the target never goes below the table (5 mm above it) or beyond the arm’s reach (45 cm from the base,
measured
horizontally). Below the header,
the terminal shows a live panel; this is one, captured halfway through the scripted run below:

```text
• RECORDING  episode 2 of 3 · seed 1 · 0.7 s of 60 s
  Gripper  x 0.220  y 0.000  z 0.130 m · pitch 32° · roll 1° · open 28 %
  Step     2 mm · 2° · 5 % per press
  Recording episode 2 (seed 1).
```

**Pitch** is the angle of the gripper below the horizontal (90° points straight down). The arm has five
joints, one fewer than a free 3-D pose needs, so the controller puts the tip exactly where you ask first and
holds the pitch as closely as the joint limits allow. When the arm cannot follow (a joint limit, a tilt the
wrist cannot hold there, or the edge of the workspace), the panel says `▲ At a limit` and the target stops
where the gripper really is, pitch included; move another way, or tilt, to go on.

!!! note "Which episodes are saved"

    A success ends the episode by itself and is always saved. An episode that runs out of time or that you end
    with Enter is left out unless you pass `--keep-failures`; Backspace always leaves it out. Every finished
    attempt uses the next `train` seed (0, 1, 2, …), saved or not, so the same keys give the same dataset.
    Enter or Backspace before the first recorded step changes nothing (a double tap is not a stop). Ctrl-C or
    Esc keeps the saved episodes and drops the one in progress, whose seed the next run uses again; run the
    same command again to continue.

## Record without a keyboard: key scripts

`--keys-from FILE` replays key presses from a file instead of the keyboard: one line per control step, keys
separated by spaces, `wait N` for `N` steps without a key, `#` for comments. Scripts make teleoperation
repeatable (tests, lessons, a demo for your notes). `benchtop_sim.teleop.script.reach_key_script` writes the
presses a person would type to touch the `reach` target, at the fine step:

```python
from pathlib import Path

from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
from benchtop_sim.teleop.script import reach_key_script

env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
lines = reach_key_script(env, seeds=[0, 1, 2])
env.close()
Path("reach-keys.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "lines")
```

It prints `279 lines`. For seed 0 the file holds `-` (fine steps), `enter`, then `s` 8 times, `d` 39 times
and `f` 39 times (the target is about 16 mm nearer the base, 78 mm to the right and 78 mm lower than the
gripper), and `wait 90`; then the same for seeds 1 and 2.

**Predict.** Each episode ends with 90 idle steps after the last jog, and `reach` succeeds once the tip has
stayed inside the target sphere (2 cm radius) for 0.5 s (15 steps). Will every episode use all 90 idle steps?

**Run.**

```bash
MUJOCO_GL=egl uv run benchtop teleop reach --episodes 3 --keys-from reach-keys.txt
```

```text
benchtop teleop · reach
  Dataset   outputs/benchtop/teleop/reach (local/reach-teleop)
  Episodes  3 · successful episodes only · 60 s limit each
  Seeds     train, from 0 · region in_distribution
  Cameras   front, wrist · 128×128 px · MP4 video
  Input     key script reach-keys.txt (546 steps)
  seed      0  success        92 frames  saved
  seed      1  success       126 frames  saved
  seed      2  success        71 frames  saved
✓ Saved 3 episodes (289 frames) to outputs/benchtop/teleop/reach
  Seeds used  3
  Successful  3 of the saved episodes
  Left out    none
  Train       lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false --dataset.repo_id=local/reach-teleop --dataset.root=outputs/benchtop/teleop/reach --output_dir=outputs/train/reach-teleop-act
```

**Explain.** No: the success condition ends an episode on the first step it holds, so each episode stops a
little after the arm settles (92, 126 and 71 frames, about 3 s, 4.2 s and 2.4 s). The unused idle lines pass
while the next seed waits in the ready state, where nothing is recorded. The dataset loads in LeRobot like any
other:

```python
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset("local/reach-teleop", root="outputs/benchtop/teleop/reach")
print(dataset.meta.total_episodes, dataset.meta.total_frames)  # 3 289
```

The recording log (`meta/benchtop/recording.json`) keeps each episode’s seed, starting poses, outcome, why it
ended (`ended_by`: `success`, `time_limit`, `operator` or `discarded`) and the input (`keyboard`, `gamepad` or
`script`).

## Use a gamepad

If `pygame` is installed (`uv pip install pygame`; it is optional, LGPL-2.1 licensed and never a Benchtop
dependency, so you install it yourself) and a game controller is plugged in, `benchtop teleop` uses it alongside the keyboard; `--input gamepad` insists on one.

| Control | Moves |
| --- | --- |
| Left stick | gripper forward / back and left / right |
| Right stick | gripper up / down; wrist roll |
| D-pad up / down | tilt the tip up / down |
| Left / right trigger | close / open the gripper |
| A · B · Y · Back | start or end an episode · discard it · back to the start pose · quit |
| Left / right shoulder | slower / faster |

A stick pushed all the way moves the tip at 0.12 m/s at the normal level. The buttons follow SDL’s standard
game-controller layout (Xbox, PlayStation and most USB pads). Our CI has no gamepad: the mapping from sticks
and buttons to moves is tested, and reading the device is tested against a stand-in for `pygame`.

## Drive the simulation with a leader arm

With a calibrated SO-101 leader, LeRobot itself drives the simulation: Benchtop exports the task as an EnvHub
folder, and LeRobot’s sim robot (`--robot.type=sim`) loads it. `benchtop teleop` prints the three commands:

```bash
uv run benchtop teleop reach --leader-port /dev/ttyACM0 --leader-id my_leader
```

```text
benchtop teleop · reach · leader arm
  LeRobot reads the leader and drives the simulation; nothing here moves a real arm.

  1. Export the task once
  benchtop envs export reach --out envhub/reach

  2. Try it (Ctrl-C to stop)
  lerobot-teleoperate --robot.type=sim --robot.env.type=envhub --robot.env.hub_path=./envhub/reach --robot.env.trust_remote_code=true '--robot.env.make_env_kwargs={"image_size": [128, 128], "episode_length": 1800}' --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=my_leader --fps=30

  3. Record
  lerobot-record --robot.type=sim --robot.env.type=envhub --robot.env.hub_path=./envhub/reach --robot.env.trust_remote_code=true '--robot.env.make_env_kwargs={"image_size": [128, 128], "episode_length": 1800}' --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=my_leader --dataset.repo_id=local/reach-leader --dataset.root=outputs/benchtop/teleop/reach-leader '--dataset.single_task=Touch the red sphere with the gripper tip and hold it there.' --dataset.fps=30 --dataset.num_episodes=5 --dataset.episode_time_s=120 --dataset.reset_time_s=0 --dataset.push_to_hub=false --dataset.no_stamp=true --play_sounds=false
```

Run them from the repository root with `uv run` in front. While `lerobot-record` runs, LeRobot’s own keys
apply: → ends the current episode early (and keeps it), ← records it again, Esc stops the recording. Find the port with `lerobot-find-port`; the id is the
one you gave when you calibrated the leader (`lerobot-calibrate --teleop.type=so101_leader
--teleop.port=<port> --teleop.id=<id>`). The flags that matter:

- `episode_length` (in `make_env_kwargs`) is the simulation’s own step limit, 60 s at 30 fps here.
  `--dataset.episode_time_s` is a wall-clock safety net set well past it, because a computer that renders the
  cameras slower than 30 frames a second would otherwise cut episodes short.
- `--dataset.push_to_hub=false` keeps the dataset on your disk (LeRobot uploads by default), and
  `--dataset.no_stamp=true` keeps the `repo_id` as printed (LeRobot otherwise appends the date and time).
- `--fps=30` must equal the simulator’s control rate; LeRobot refuses other rates.
- `--cameras`, `--height`, `--width` and `--region` go into `make_env_kwargs`; options that only Benchtop’s
  own recorder uses (`--keys-from`, `--keep-failures`, `--first-seed`, …) are refused rather than ignored.
- LeRobot stores one instruction for every episode (`single_task`). For `sort`, whose instruction names a
  cube colour that changes from seed to seed, record with `benchtop teleop` instead.
- LeRobot resets the simulation without a seed, so leader episodes start from random states that the
  recording log cannot replay and that are not limited to the `train` seeds. Use `benchtop teleop` when you
  need seeded, replayable episodes.

The leader only reports where it is; nothing in these commands moves a real arm. To watch the simulated
cameras while you teleoperate, LeRobot’s `--display_data=true` needs its viewer, which is not part of a
Benchtop install (we have not tested it).

## Options

| Option | Default | What it changes |
| --- | --- | --- |
| `--episodes` | `5` | Episodes the dataset should hold |
| `--out` | `outputs/benchtop/teleop/<task>` | Dataset folder; a recording there resumes |
| `--cameras` | `front,wrist` | Cameras to record, or `none` for a state-only dataset |
| `--height`, `--width` | `128` | Image size, pixels (32 minimum) |
| `--video` / `--images` | video | MP4 video (small) or PNG images |
| `--keep-failures` | off | Also save episodes that ran out of time or that you ended early |
| `--seconds` | `60` | Time limit of one episode |
| `--first-seed` | `0` | First `train` seed |
| `--region` | `in_distribution` | Where episodes start (`extrapolation` for the outer ring) |
| `--checkpoint-every` | `5` | Make the dataset durable every N episodes (a crash loses at most N) |
| `--repo-id` | `local/<task>-teleop` | The LeRobot `repo_id` stored in the dataset |
| `--input` | `auto` | `keyboard`, `gamepad`, or both when a pad is found |
| `--viewer` / `--no-viewer` | auto | MuJoCo’s viewer window: on when keys come live and a display exists |
| `--keys-from` | none | Replay a key script instead of reading the keyboard |
| `--leader-port`, `--leader-id` | none | Print the leader-arm commands instead of teleoperating |
| `--json` | off | Print the summary as JSON |

## When something goes wrong

| You see | Likely cause | What to do |
| --- | --- | --- |
| `benchtop teleop needs an interactive terminal` | Input is piped or redirected | Run it in a terminal window, or use `--keys-from` |
| `No viewer window (…)` | No display, or macOS without `mjpython` | Watch nothing and record anyway, run under `mjpython` on macOS, or pass `--no-viewer` |
| Keys do nothing | The viewer window has the focus | Click the terminal: keys are read there |
| `▲ At a limit` | A joint limit, a tilt the wrist cannot hold there, or the edge of the workspace | Move back, or tilt with T / G |
| Exit status 139 or an OpenGL error | No offscreen rendering | `MUJOCO_GL=egl`, or `--cameras none`; then `benchtop doctor` |
| `▲ Stopped with 2 of 5 episodes` | You quit early (exit status 1) | Run the same command again to continue |

## How this is tested

The tests replay scripted key events through the real controller, simulator and recorder:
[`test_teleop_cli.py`](https://github.com/StardustModulator/benchtop-lab/blob/main/packages/benchtop-lab/tests/test_teleop_cli.py)
records the three-episode `reach` dataset above (state-only in the default suite, with both cameras as video in
the `render` suite) and loads it with LeRobot; key-to-action mapping, the controller and the gamepad mapping
are tested in `benchtop-sim`. For the leader route,
[`tests/test_teleop_leader_route.py`](https://github.com/StardustModulator/benchtop-lab/blob/main/tests/test_teleop_leader_route.py)
(`slow`) parses the printed commands with LeRobot’s own `RecordConfig` and `TeleoperateConfig`, then runs
them on a real export with the leader’s `--teleop.*` flags swapped for a scripted-key plugin, because CI has
no leader arm.
