---
title: Record demonstrations
description: Record scripted-expert demonstrations of a Benchtop task as a LeRobotDataset v3 with benchtop demo, resume an interrupted recording, and train ACT on it with lerobot-train.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Record demonstrations

`benchtop demo` runs a task's scripted expert and saves what it saw and did as a LeRobotDataset v3, the format
`lerobot-train` reads. One command gives you a dataset that a policy can learn from, with every episode's seed,
starting poses and outcome kept alongside it.
{ .lead }

Three terms carry this page:

- A **demonstration** is one episode of an expert doing the task: at every control step (30 per second) the
  dataset stores the joint positions, the object poses, the camera images, the joint targets the expert sent
  (the **action**), and the task instruction.
- A **seed** is the number that decides an episode's starting state. Demonstrations use the task's `train`
  seeds (0, 1, 2, …), so the `val` and `exam` seeds stay unseen until you evaluate.
- The **recording log** is `meta/benchtop/recording.json` inside the dataset. It records the settings, each
  saved episode's seed, starting joints and object poses, outcome and metrics (and the route around the wall
  for `obstacle_place`), and the seeds that were left out.

## Before you start

You need a source install of Benchtop Lab ([Install from source](../start/install.md)). Run the commands from
the repository root and prefix them with `uv run`. On a Linux machine without a display (a server, CI, WSL),
set `MUJOCO_GL=egl` so MuJoCo can render the cameras offscreen; `benchtop doctor` checks this for you.

Every task has a scripted expert. Before you record, check that it does the task well on the seeds you will
use (next section).

## Check the expert first

A dataset is only as good as the expert that recorded it. `benchtop envs expert-report` runs a task's expert on
a run of seeds (200 from seed 0 by default) without recording anything, and reports how often it succeeds,
how far each episode got, how the metrics are spread and every seed that failed, with the reason.

*Predict* before you run it: `obstacle_place` has two equally good ways around the wall. If the expert always
took the same one, what would a policy trained on its demonstrations learn about the other?

This run is the `obstacle_place` expert on seeds 0–199 (55 s on one CPU core of the build machine):

```console
$ NO_COLOR=1 uv run benchtop envs expert-report obstacle_place
Expert report  obstacle_place
  Region      in_distribution
  Seeds       0–199 (200 episodes)
  Time limit  450 steps (15 s at 30 fps)

✓ 200 of 200 episodes succeeded (100%). With 95% confidence the true success rate is between 98% and
100%.

Stages  how far the episodes got
  Stage   Reached   Share
  ───────────────────────
  reach       200    100%
  grasp       200    100%
  route       200    100%
  place       200    100%

Routes  which way the cube went around the wall
  Route   Drawn   Taken   Share
  ─────────────────────────────
  left      100     100     50%
  right     100     100     50%
  none        —       0      0%
  ✓ Balanced: left is 50% of the 200 routes taken (target 45–55%). Every episode took the route it drew.

Metrics  over every episode; names as in info["metrics"]
  Metric                     Unit    Median   90th pct       Max
  ──────────────────────────────────────────────────────────────
  episode_s                  s        9.667      9.700    10.200
  collisions_with_obstacle   count        0          0         0
  drops                      count        0          0         0
  final_object_error_m       m        0.009      0.011     0.013
  joint_jerk                 °/s³    8028.9     8970.3   11462.0
  max_contact_force          N         98.3      102.6     107.5
  min_object_error_m         m        0.007      0.010     0.012
  path_length_m              m        0.614      0.638     0.671

Failures
  ✓ No failed seeds.

Run again: benchtop envs expert-report obstacle_place --episodes 200 --seed 0
```

*Explain*: the expert does not pick the route from what it sees. It flips a seeded coin for each pair of
seeds and sends the two episodes of a pair opposite ways, so any run of consecutive seeds holds both routes
in equal numbers, and the same seed always takes the same route ([ADR-037](../DECISIONS.md#adr-037-the-obstacle_place-expert-draws-its-route-from-the-episode-seed-and-envs-expert-report)).
**Drawn** is the route the expert chose and **Taken** the way the cube actually went. A policy trained on these
demonstrations sees both routes from the same kind of scene, which is what P5 studies.

The success line starts with ✓ only when every seed succeeded, and with ▲ when any failed (check the interval
against your own bar, such as the ≥ 95% an expert needs before it records data). The balance verdict needs at
least 200 episodes around the wall; a shorter run gets a neutral • note with the share and the count instead.

| Option | Default | What it changes |
| --- | --- | --- |
| `--episodes N`, `--seed S` | 200, 0 | Run seeds `S` to `S + N − 1` |
| `--region` | `in_distribution` | `extrapolation` runs the ring around the training region |
| `--videos DIR` | off | Replay the failed seeds (and one success per route) into MP4 files with the front and wrist cameras side by side, and save `report.json`; needs `MUJOCO_GL=egl` without a display |
| `--max-videos N` | 5 | At most this many failed seeds get a video |
| `--json` | off | Print the whole report, every episode included, as JSON |

## Record a dataset

This run recorded three `pick_lift` demonstrations with both cameras:

```console
$ MUJOCO_GL=egl uv run benchtop demo pick_lift --episodes 3
benchtop demo · pick_lift
  Dataset   outputs/benchtop/demos/pick_lift (local/pick_lift-demo)
  Episodes  3 · successful episodes only
  Seeds     train 0–15, at most 16 tried
  Cameras   front, wrist · 128×128 px (height × width) · MP4 video
  Region    in_distribution
  seed      0  success       172 frames  saved  1/3
  seed      1  success       173 frames  saved  2/3
  seed      2  success       172 frames  saved  3/3
✓ Saved 3 episodes (517 frames) to outputs/benchtop/demos/pick_lift
  Seeds tried  3
  Successful   3 of the saved episodes
  Left out     0 timed out · 0 expert errors
  Train        lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false --dataset.repo_id=local/pick_lift-demo --dataset.root=outputs/benchtop/demos/pick_lift --output_dir=outputs/train/pick_lift-act
```

In a terminal you see a progress bar instead of one line per episode. The dataset is 1.1 MB on disk:

```text
outputs/benchtop/demos/pick_lift/
├── data/chunk-000/file-000.parquet                      joints, object poses, actions, timestamps
├── videos/observation.images.front/chunk-000/file-000.mp4
├── videos/observation.images.wrist/chunk-000/file-000.mp4
└── meta/
    ├── info.json, stats.json, tasks.parquet, episodes/   LeRobot's metadata
    └── benchtop/recording.json                           the recording log
```

The columns are the ones a LeRobot policy expects:

| Feature | Shape | Contents |
| --- | --- | --- |
| `observation.state` | 6 | Measured joint positions: degrees for the arm, 0–100 for the gripper |
| `observation.environment_state` | 7 per object | Each object's position (metres) and orientation (a `w, x, y, z` quaternion) |
| `observation.images.front`, `observation.images.wrist` | height × width × 3 | Camera frames |
| `action` | 6 | The joint targets the expert sent at that step |

## Choose what to record

| Option | Default | What it changes |
| --- | --- | --- |
| `--episodes N` | 50 | Episodes the dataset should hold |
| `--out DIR` | `outputs/benchtop/demos/<task>` | Where the dataset goes |
| `--cameras front,wrist` | both | Cameras to record; `--cameras none` gives a state-only dataset, the fastest to record and train on |
| `--height`, `--width` | 128, 128 | Image size in pixels, from 32 up to 480 × 640 |
| `--images` | video | Store PNG images instead of MP4 video (larger, but no video decoding when training) |
| `--keep-failures` | off | Also save episodes that ran out of time; by default only successes are saved |
| `--region` | `in_distribution` | Where episodes start; `extrapolation` is the ring around it |
| `--first-seed`, `--max-attempts` | 0, 2 × episodes + 10 | Which train seeds to try, and how many at most |
| `--noise DEG`, `--noise-correlation R` | 0, 0.9 | Disturb the arm's executed targets by DEG degrees (standard deviation per joint, correlated from step to step by R) while the dataset keeps the expert's clean targets; see below |

Episode *k* always uses seed `first-seed + k`, whether it was saved or left out, so the same command records
the same dataset on any machine. An episode is **left out** when it ran out of time (unless you pass
`--keep-failures`) or when the expert gave up because it could not plan a move. The summary lists those seeds,
so you can watch one with `benchtop envs view <task> --seed <seed>`.

## Teach recovery with noise

A policy trained on clean demonstrations has only seen the expert's own path, so its first small mistake
takes it somewhere no demonstration went, and the errors compound (*covariate shift*). `--noise 1.0` fixes
that at the source, as DART does (*Disturbances for Augmenting Robot Trajectories*,
[Laskey et al., 2017](https://arxiv.org/abs/1703.09327)): while recording, the arm executes the expert's target
plus a slowly drifting disturbance of about one degree per joint, and each frame stores the expert's clean
target, so the dataset shows how to get back on track. The gripper is never disturbed, and the disturbance
comes from the episode's seed, so the recording is still reproducible. Some disturbed episodes fail (the
expert does not replan) and are left out as usual, so allow more attempts:

```bash
uv run benchtop demo pick_place --cameras none --episodes 400 --noise 1.0 --max-attempts 1000
```

On P3's exam, the [MLP recipe](../reference/training-recipes.md) with 30-step chunks succeeded 54 times in 100
after training on these demonstrations, against 19 on 400 clean ones and 35 on 1,000 clean ones (one training
run each; `baselines/calibration/p3-exam.json`, ADR-048).

## Interrupt and resume

Press Ctrl-C at any time. Every saved episode is kept, and running the same command again continues with the
next seed. You can also grow a finished dataset by asking for more episodes:

```console
$ MUJOCO_GL=egl uv run benchtop demo pick_lift --episodes 5
benchtop demo · pick_lift
  Dataset   outputs/benchtop/demos/pick_lift (local/pick_lift-demo)
  Episodes  5 · successful episodes only
  Seeds     train 0–19, at most 20 tried
  Cameras   front, wrist · 128×128 px (height × width) · MP4 video
  Region    in_distribution
  Resuming: 3 episodes saved, 3 seeds tried.
  seed      3  success       173 frames  saved  4/5
  seed      4  success       172 frames  saved  5/5
✓ Saved 5 episodes (862 frames) to outputs/benchtop/demos/pick_lift
  Seeds tried  5
  Successful   5 of the saved episodes
  Left out     0 timed out · 0 expert errors
  Train        lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false --dataset.repo_id=local/pick_lift-demo --dataset.root=outputs/benchtop/demos/pick_lift --output_dir=outputs/train/pick_lift-act
```

A resume must use the same settings (task, cameras, image size, storage, region, filter, first seed); if they
differ, `benchtop demo` stops and names the setting that changed. Every 10 episodes (`--checkpoint-every`) the
dataset is checkpointed, so even if the process is killed (a closed terminal, a dropped SSH session) you lose
at most the episodes since then: the next run removes the unfinished files and carries on. Only one command
can record into a folder at a time; a second one stops with an error instead of touching the first one's
files.

## Train a policy on it

The summary ends with a `lerobot-train` command for ACT on the CPU. It trains with LeRobot's defaults
(100,000 steps), which takes hours on a CPU; add `--steps=2000` for a first look. Two notes:

- `--policy.push_to_hub=false` keeps the trained policy on your machine. Benchtop Lab never uploads anything
  for you.
- ACT starts from an ImageNet-trained ResNet-18, which `lerobot-train` downloads once. Offline, add
  `--policy.pretrained_backbone_weights=null` to train the backbone from scratch.
- `lerobot-train` refuses an `--output_dir` that already exists, so give a second run a new one.

`lerobot-train` needs the `accelerate` package (LeRobot's `training` extra); the source install's
`uv sync --all-groups` includes it.
Our test suite records a two-camera `reach` dataset with `benchtop demo` and runs this command on it on every
pull request, with a tiny ACT, no pretrained backbone and 10 steps.
