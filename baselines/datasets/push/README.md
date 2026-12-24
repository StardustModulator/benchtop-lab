---
license: cc-by-4.0
pretty_name: Benchtop Lab reference demonstrations, push (SO-101, MuJoCo)
task_categories:
  - robotics
tags:
  - LeRobot
  - so101
  - so_follower
  - benchtop-lab
  - simulation
  - mujoco
  - scripted-expert
  - push
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files: data/*/*.parquet
---

# Benchtop Lab reference demonstrations · `push`

30 scripted-expert demonstrations of the `push` task on a simulated SO-101 arm, as a LeRobotDataset v3: joint positions, object poses, two camera views and the expert's actions at every step. It is one of Benchtop Lab's [reference datasets](https://github.com/StardustModulator/benchtop-lab/tree/main/baselines/datasets), the yardstick for your own recordings.

| | |
| --- | --- |
| Task | `push`: Push a cube across the table into a goal circle and leave it there at rest. |
| Robot | SO-101 follower (`so_follower`), simulated in MuJoCo |
| Episodes | 30 successful demonstrations, `train` seeds 0–29 |
| Frames | 4,861 at 30 fps (2.7 min) |
| Cameras | `front`, `wrist`, 128 × 128 |
| Doctor score | 95/100 |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| LeRobot `repo_id` | `local/push-reference` (local; not on the Hugging Face Hub) |

## What is in it

| Feature | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `observation.state` | float32 | 6 | Joint positions in degrees, zero at mid-range; gripper 0 = closed, 100 = open |
| `observation.environment_state` | float32 | 14 | Object poses: position in metres and orientation as a unit quaternion (w, x, y, z), in the world frame: `cube.x`, `cube.y`, `cube.z`, `cube.qw`, `cube.qx`, `cube.qy`, `cube.qz`, `goal.x`, `goal.y`, `goal.z`, `goal.qw`, `goal.qx`, `goal.qy`, `goal.qz` |
| `observation.images.front` | video | 128 × 128 × 3 | The `front` camera, 128 × 128 RGB, stored as MP4 video (AV1) |
| `observation.images.wrist` | video | 128 × 128 × 3 | The `wrist` camera, 128 × 128 RGB, stored as MP4 video (AV1) |
| `action` | float32 | 6 | Joint position targets the expert sent, in the units and order of `observation.state` |
| `timestamp` | float32 | 1 | Seconds since the episode started |
| `frame_index` | int64 | 1 | Frame number within the episode |
| `episode_index` | int64 | 1 | Episode number |
| `index` | int64 | 1 | Frame number within the dataset |
| `task_index` | int64 | 1 | Row of `meta/tasks.parquet` holding the instruction |

Joint order: `shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos`, `gripper.pos`.

## How it was made

Benchtop Lab's scripted expert for `push` ran in the MuJoCo simulator (`benchtop_sim` 0.1.0.dev0) on the task's `train` seeds 0–29, starting in the `in_distribution` region. Each episode goes through the stages `contact`, `push`, `settle` and ends on the first step where the task's full success condition holds (or times out after 300 steps, 10 s). Only successful episodes are saved; their seeds, starting joints and object poses, metrics and outcome are in `meta/benchtop/recording.json`, and `meta/benchtop/annotations.json` labels each one's success for the dataset doctor. Every seed tried was saved.

The same command, on the same software, rebuilds the same data (the digest in the manifest checks it; MuJoCo results can differ in the last bits across platforms):

```bash
uv run python tools/reference_datasets.py build push
```

## Dataset doctor

**Score 95/100**, 0 errors, 2 warnings, 1 info (benchtop-data 0.1.0.dev0; 17 of 17 checks ran). Every reference dataset must score at least 95. The full report, with each check's evidence, is [`doctor-report.md`](doctor-report.md) ([checks explained](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md)).

- **warning** · D6 · The state trails the action by more than 5 frames
- **warning** · D10 · Episodes follow 3 different strategies
- **info** · D13 · Could not measure where the front camera points

[What these findings mean](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/reference-datasets.md#what-the-doctor-found) for a reference dataset.

Check it yourself:

```bash
uv run benchtop data check outputs/benchtop/reference/push --annotations outputs/benchtop/reference/push/meta/benchtop/annotations.json --video --min-score 95
```

## Use it

Load it with LeRobot (0.7) from its folder:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("local/push-reference", root="outputs/benchtop/reference/push")
```

or train on it:

```bash
lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false \
  --dataset.repo_id=local/push-reference --dataset.root=outputs/benchtop/reference/push \
  --output_dir=outputs/train/push-reference-act
```

## Limitations

- **Simulated.** The images are MuJoCo renders of the SO-101 model, with no sensor noise, motion blur or lighting changes; a policy trained only on them is not ready for a real arm.
- **One expert.** A scripted expert solves each starting state the same way every time, smoothly and without hesitation, so the data show no recoveries from mistakes.
- **Successes only, 30 episodes, 3 instructions, e.g. “Move the blue cube into the green circle by pushing it.”.** It is a reference to compare your own recordings and policies with, not a benchmark training set.

## Licence and credits

The data are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them, crediting “Benchtop Lab contributors” and linking [the project](https://github.com/StardustModulator/benchtop-lab). The code that made them is Apache-2.0. The arm in the images is the SO-101 model from MuJoCo Menagerie (Apache-2.0), derived from TheRobotStudio's SO-ARM100 (Apache-2.0).
