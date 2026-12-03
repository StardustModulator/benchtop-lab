---
title: Run Benchtop tasks with LeRobot
description: Export a Benchtop task as an EnvHub folder, evaluate a policy on it with lerobot-eval, and drive it as a simulated SO-101 with lerobot-record.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Run Benchtop tasks with LeRobot

Every Benchtop task can be handed to LeRobot's own commands. You export the task as a folder, then point
`lerobot-eval` or `lerobot-record` at it, exactly as you would point them at any other LeRobot environment.
Our contract tests run the export, evaluation and simulated-recording commands on this page on every pull
request; the one command that needs a real leader arm is marked as such.
{ .lead }

Two LeRobot ideas carry this page:

- An **EnvHub environment** is a folder (or a Hugging Face repository) with an `env.py` that defines a
  `make_env` function. LeRobot imports that file and asks it for environments. Because importing it runs its
  code, LeRobot only does so when you pass `trust_remote_code=true`.
- A **sim robot** (`--robot.type=sim`) wraps a simulated environment behind the same interface as a real
  robot, so recording, teleoperation and replay commands drive the simulation as if it were the arm on your
  desk.

## Before you start

You need a source install of Benchtop Lab ([Install from source](../start/install.md)); it brings LeRobot 0.7
and MuJoCo. Run every command below from the repository root.

On a Linux machine without a display (a server, CI, WSL), tell MuJoCo to render offscreen through EGL. On a
laptop with a screen, or on macOS, skip this.

```bash
export MUJOCO_GL=egl
```

## Export a task

The export is a self-contained folder: it carries its own copy of the simulator, so LeRobot can load it
without Benchtop Lab installed, on another machine, or later as a Hugging Face repository.

```bash
uv run python -c "from benchtop_sim.envhub import export; export('reach', './envhub/reach')"
```

| In `envhub/reach/` | What it is |
| --- | --- |
| `env.py` | What LeRobot imports: `make_env(n_envs, use_async_envs, **options)` and the `LEROBOT_SIM` conventions |
| `_vendor/benchtop_sim/` | A copy of the simulator and the SO-101 model (about 18 MB, mostly meshes) |
| `requirements.txt` | The three packages it needs, pinned: `mujoco`, `gymnasium`, `numpy` |
| `README.md` | The task card: the task, what LeRobot sees, its metrics, the options and these commands |
| `benchtop_export.json` | The task name, versions, and a SHA-256 checksum of every file |
| `LICENSE`, `NOTICE` | Apache-2.0 for the code; the SO-101 model keeps its own licence |

Exporting the same source twice gives byte-identical folders. To check that nobody edited a folder since it was
exported, compare it with its checksums:

```bash
uv run python -c "from benchtop_sim.envhub import verify; print(verify('./envhub/reach') or 'intact')"
```

To export all seven tasks at once, each to `./envhub/<task>`, use the command line:

```bash
uv run benchtop envs export --all
```

It prints one row per task (about 18 MB each) and checks every target folder before writing anything, so a
folder it may not replace stops the run with nothing changed.

!!! note "Re-exporting"
    `export` refuses to write into a folder that already holds something. Pass `overwrite=True` (the
    command's `--overwrite`) to replace an earlier export; a folder that is not an export, or an export
    you have added files to, is never replaced.

!!! warning "Start local paths with `./`"
    LeRobot reads a path that is not an existing folder as a Hugging Face repository id, so
    `--env.hub_path=envhub/reach` run from the wrong directory would download and run the `env.py` of a
    repository called `envhub/reach`. A path that starts with `./` (or `/`) can never be a repository id, so a
    mistake stops with an error instead. Every command here uses `./envhub/reach`.

## See what LeRobot sees

**Predict** before you run it: which observation keys will a LeRobot policy receive, and with which shapes?

```python title="see.py"
from benchtop_core.compat import make_hub_env

envs = make_hub_env("./envhub/reach", trust_remote_code=True, image_size=[96, 96])
vector = envs["reach"][0]
for feature in vector.descriptor.features:
    print(f"{feature.name:26} {feature.dtype:8} {feature.shape}")
print("robot_type:", vector.descriptor.robot_type, "| fps:", vector.descriptor.fps)
vector.close()
```

**Run** it (`uv run python see.py`). Output from our run:

```text
observation.images.front   uint8    (96, 96, 3)
observation.images.wrist   uint8    (96, 96, 3)
observation.state          float32  (6,)
robot_type: so_follower | fps: 30
```

**Explain.** LeRobot renames the environment's raw observation (`pixels` and `agent_pos`, see
[SO-101 conventions](../start/conventions.md)) to its canonical keys: one `observation.images.<camera>` per
camera, as height × width × 3 colour bytes, and `observation.state`, the six joint positions. The robot type is
`so_follower`, the name LeRobot uses for the real SO-101 follower arm, so data recorded in simulation is labelled
like data from the real arm.

## Evaluate a policy

`lerobot-eval` runs a policy for a number of episodes and reports how many succeeded.

```bash
uv run lerobot-eval \
  --policy.path=<checkpoint>/pretrained_model --policy.device=cpu \
  --env.type=envhub --env.hub_path=./envhub/reach --env.trust_remote_code=true \
  --env.make_env_kwargs='{"image_size": [32, 32], "episode_length": 8}' \
  --eval.n_episodes=2 --eval.batch_size=1 --seed=1000 \
  --output_dir=outputs/eval/reach
```

`<checkpoint>` is any LeRobot policy checkpoint whose inputs are the three features above at the image size you
pass. You train your first one in Project 3; our contract test builds a tiny **untrained** ACT policy, which
moves the arm more or less at random. To build it and run this evaluation yourself, run the contract test
(`MUJOCO_GL=egl uv run pytest tests/test_lerobot_envhub_contract.py -m slow -k eval -q`). With it, LeRobot
printed:

```text
Success rate 0.0% (0/2 episodes, 95% Wilson interval 0.0% to 65.8%)
```

Two episodes say very little: the [Wilson interval](../concepts/wilson-interval.md) runs from 0% to 65.8%, so a
policy that succeeds half the time could easily score 0/2. Real evaluations use far more episodes. The run also
writes `eval_info.json` (the numbers per task and overall), `task_descriptions.json` and one video per episode
under `--output_dir`.

!!! tip "Keep images small on a CPU"
    Rendering is the slow part of the simulation, a few steps per second at 128 × 128 with both cameras on a
    CPU (see ADR-015 in the [decisions](../DECISIONS.md)). The commands here use 32 × 32 images and 8-step
    episodes so they finish in seconds.

### Check a grade with lerobot-eval

For a deterministic policy such as ACT, `benchtop grade` and `lerobot-eval` count the same successes, episode
for episode, when they run the same checkpoint on the same seeds with the same environment options. To repeat
one unperturbed `train` or `val` suite of a grading run with LeRobot, match these settings:

| In the rubric or `results.json` | In `lerobot-eval` |
| --- | --- |
| The suite's task | `--env.hub_path` of that task's export |
| The rubric's camera inputs, `image_size` and `environment_state` | `cameras`, `image_size` and `environment_state` in `--env.make_env_kwargs` |
| The suite's `region` | `region` in `--env.make_env_kwargs` |
| The suite's seeds, `val` split: 1000000000, 1000000001, … | `--seed=1000000000` and `--eval.n_episodes` (`train` seeds start at 0) |
| `benchtop grade --device` | `--policy.device` |
| `benchtop grade --rename-map` | `--rename_map` |
| The suite's `perturbation` | No match: an export has no perturbation option, so only unperturbed suites can be repeated |

For example, eight `val` episodes in the outer region, for a checkpoint that reads the joint state, the object
poses and a 16 × 16 front camera:

```bash
uv run lerobot-eval \
  --policy.path=<checkpoint>/pretrained_model --policy.device=cpu \
  --env.type=envhub --env.hub_path=./envhub/reach --env.trust_remote_code=true \
  --env.make_env_kwargs='{"cameras": ["front"], "image_size": [16, 16], "environment_state": true, "region": "extrapolation"}' \
  --eval.n_episodes=8 --eval.batch_size=1 --seed=1000000000 \
  --output_dir=outputs/eval/reach-val
```

`eval_info.json` then lists one success flag per episode under `per_task[0].metrics.successes`, in seed order,
to compare with the episodes in `results.json`. Three things cannot be matched episode by episode:

- **Exam suites.** Their seeds are salted per task rather than consecutive, and `lerobot-eval` only runs
  consecutive seeds from `--seed`.
- **Perturbed suites.** The export has no perturbation option.
- **Policies that sample**, such as Diffusion. The grader reseeds torch with each episode's seed (ADR-034), while
  `lerobot-eval` seeds it once with `--seed`, so the same episode draws different noise. Both still estimate the
  same success rate, so the two rates should agree within their intervals; single episodes may not.

`lerobot-eval` films every evaluation, so it needs at least one camera even when the policy reads none.

## Drive the simulation as a robot

With `--robot.type=sim`, LeRobot's recording command treats the exported task as an SO-101 follower. Each
action it sends advances the simulation by one 1/30 s step, and an episode ends when the task succeeds or runs
out of steps.

With a real SO-101 **leader arm** plugged in (the arm you move by hand), recording demonstrations in simulation
looks like this. Find the port with `lerobot-find-port`, and use the `id` you gave the leader arm when you
calibrated it. This command needs the hardware, so CI runs it with the leader swapped for a scripted
teleoperator (below); `benchtop teleop <task> --leader-port <port> --leader-id <id>` prints it for any task.

```bash
uv run lerobot-record \
  --robot.type=sim --robot.env.type=envhub \
  --robot.env.hub_path=./envhub/reach --robot.env.trust_remote_code=true \
  --teleop.type=so101_leader --teleop.port=<port> --teleop.id=<leader_id> \
  --dataset.repo_id=local/reach-demos --dataset.root=outputs/datasets/reach-demos \
  --dataset.single_task="Reach the red target and hold." \
  --dataset.fps=30 --dataset.num_episodes=2 --dataset.reset_time_s=0 \
  --dataset.push_to_hub=false --play_sounds=false
```

The flags that matter for a simulation:

- `--dataset.fps=30` must equal the simulator's control rate; LeRobot refuses to record otherwise.
- `--dataset.reset_time_s=0`: a simulation resets itself between episodes, so there is no pause for tidying up.
- `--dataset.push_to_hub=false`: LeRobot uploads finished datasets to the Hugging Face Hub **by default**. Keep
  this flag unless you mean to publish.
- `--play_sounds=false` silences the spoken prompts.

Our CI has no leader arm, so the contract test swaps in a small teleoperator plugin that "presses" a fixed
sequence of keys, each nudging one joint by a few degrees, the way a keyboard joint jogger would. This is the
command it runs, and you can run it yourself:

```bash
PYTHONPATH=tests/plugins uv run lerobot-record \
  --robot.type=sim --robot.env.type=envhub \
  --robot.env.hub_path=./envhub/reach --robot.env.trust_remote_code=true \
  --robot.env.make_env_kwargs='{"image_size": [32, 32], "episode_length": 8}' \
  --teleop.type=benchtop_scripted_keys --teleop.discover_packages_path=benchtop_scripted_keys \
  --teleop.keys=qqwwee..rrttyyhh --teleop.step=1.5 \
  --dataset.repo_id=local/reach-sim --dataset.root=outputs/datasets/reach-sim \
  --dataset.single_task="Reach the red target and hold." \
  --dataset.fps=30 --dataset.num_episodes=2 --dataset.episode_time_s=60 --dataset.reset_time_s=0 \
  --dataset.push_to_hub=false --dataset.no_stamp=true --play_sounds=false
```

It records two episodes of eight frames each. Open the result with Benchtop's dataset reader:

```python
from benchtop_core.compat import open_dataset

dataset = open_dataset("outputs/datasets/reach-sim")
print(dataset.info.robot_type, dataset.info.total_episodes, dataset.info.total_frames)
# so_follower 2 16
```

The same `--robot.type=sim --robot.env.type=envhub --robot.env.hub_path=... --robot.env.trust_remote_code=true`
flags work with `lerobot-teleoperate`, `lerobot-replay` and `lerobot-rollout`. `lerobot-teleoperate` is tested
(see [Teleoperate the arm](teleop.md#drive-the-simulation-with-a-leader-arm), whose `benchtop teleop
--leader-port` prints these commands for any task); `lerobot-replay` and `lerobot-rollout` are not tested yet.

## Options

Pass options to the task as JSON, in `--env.make_env_kwargs` for `lerobot-eval` and in
`--robot.env.make_env_kwargs` for the sim robot. Every option has a default, so you can leave all of them out.

| Option | Default | What it changes |
| --- | --- | --- |
| `cameras` | `["front", "wrist"]` | Cameras to observe, in order; `[]` gives a state-only environment (fastest) |
| `image_size` | `[128, 128]` | Height and width of every image, in pixels |
| `episode_length` | `null` | Step limit; `null` keeps the task's own (150 steps, 5 s, for `reach`) |
| `environment_state` | `false` | Add `observation.environment_state`: the true object poses (privileged) |
| `joint_noise` | `3` | Half-width of the random offset on each starting joint (degrees; gripper percent) |
| `camera_jitter_m` | `0.01` | Half-width of the random shift of the scene cameras (not the wrist camera), metres per axis |
| `region` | `"in_distribution"` | Where starting states come from: `"in_distribution"` or `"extrapolation"` |

The control rate is fixed at 30 frames per second, like the real arm, so `fps` is not an option. An unknown
option, or a value out of range, stops the command before any simulation starts, with a message listing what is
accepted.

## When something goes wrong

| You see | Likely cause | What to do |
| --- | --- | --- |
| `Repo id must be in the form 'repo_name' or 'namespace/repo_name': './envhub/reach'` | The folder does not exist where the command runs | Run from the repository root, or export the task first |
| `Refusing to execute remote code` | `trust_remote_code` is missing | Add `--env.trust_remote_code=true` (or `--robot.env.trust_remote_code=true`) for a folder you exported |
| `benchtop_export.json is missing` | `env.py` was copied without the rest of the folder | Export again; copy whole folders only |
| `exported with benchtop_sim X, but ... was already imported` | Your Python session imported another Benchtop version first | Run the command in a fresh process, or export again |
| `simulator control rate is 30 Hz` | `--dataset.fps` differs from 30 | Pass `--dataset.fps=30` |
| `FileExistsError: ... outputs/datasets/...` | A dataset is already recorded in `--dataset.root` | Choose another `--dataset.root`, delete the old one, or add `--resume=true` to append episodes |
| `Dataset names starting with 'eval_' are reserved` | The `repo_id` starts with `eval_` | Pick another name; evaluations use `lerobot-eval` |
| An OpenGL, EGL or `gladLoadGL` error | No display and no offscreen rendering | `export MUJOCO_GL=egl` (install `libegl1` on Debian or Ubuntu) |
| Under 5 steps per second | Rendering on a CPU | Use smaller `image_size`, fewer `cameras`, or `[]` for state only |

## How this is tested

The contract tests in
[`tests/test_lerobot_envhub_contract.py`](https://github.com/StardustModulator/benchtop-lab/blob/main/tests/test_lerobot_envhub_contract.py)
run the export through LeRobot's environment factory (in worker processes), `lerobot-eval` and
`lerobot-record` with the scripted teleoperator, and check what this page claims: the three observation keys,
a reported success rate, and a two-episode dataset with `robot_type=so_follower`. They are marked `slow` and run
in CI's slow job on every pull request:

```bash
MUJOCO_GL=egl uv run pytest tests/test_lerobot_envhub_contract.py -m slow -q
```

[`tests/test_grade_matches_lerobot_eval.py`](https://github.com/StardustModulator/benchtop-lab/blob/main/tests/test_grade_matches_lerobot_eval.py)
is the cross-check above: it grades one ACT checkpoint with `benchtop grade` and with `lerobot-eval` on the same
`val` seeds, in both regions, and asserts that every episode, the success count and the 95% interval agree.
That checkpoint holds one pose whatever it sees, so
[`tests/test_grade_actions_match_lerobot_rollout.py`](https://github.com/StardustModulator/benchtop-lab/blob/main/tests/test_grade_actions_match_lerobot_rollout.py)
covers the inputs: a random ACT checkpoint that reads the state, the object poses and a camera computes the same
action on every step through the grader and through `lerobot-eval`'s rollout loop. Both are marked `slow`.
