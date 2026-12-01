# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The task card: the `README.md` of an EnvHub export, generated from the task and the simulator's conventions."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final

from benchtop_sim.describe import describe_task, task_summary
from benchtop_sim.env import EnvConfig
from benchtop_sim.so101 import JOINT_LIMITS, LEROBOT_SIM
from benchtop_sim.task import Task

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["OPTION_HELP", "as_json", "task_card"]

_TAGS: Final = ("lerobot", "envhub", "robotics", "simulation", "mujoco", "so101", "benchtop-lab")

OPTION_HELP: Final[Mapping[str, str]] = {
    "cameras": "Cameras to observe, in order; `[]` gives a state-only env (fastest)",
    "image_size": "`[height, width]` of every image, pixels",
    "episode_length": "Step limit; `null` uses the task's default",
    "environment_state": "Add `observation.environment_state` (privileged object poses)",
    "joint_noise": "Half-width of the uniform noise on the initial joints (degrees; gripper percent)",
    "camera_jitter_m": "Half-width of the per-axis jitter of the scene cameras' positions (not the wrist camera), metres",
    "region": '`"in_distribution"` or `"extrapolation"` (a ring around it) for initial states',
}
"""What each `make_env` option does, for the card's options table; the defaults come from `EnvConfig`."""


def task_card(task: Task, *, version: str, pins: Mapping[str, str]) -> str:
    """Return the Markdown task card of an export.

    Args:
        task: The exported task, with its default options.
        version: The `benchtop_sim` version the export carries.
        pins: The pinned version of each requirement.

    Returns:
        The card, with Hugging Face front matter (licence, library and tags) first.
    """
    config = EnvConfig()
    fps = int(str(LEROBOT_SIM["fps"]))
    seconds = task.episode_length / fps
    lead, details = task_summary(task)
    height, width = config.image_size
    sections = [
        _front_matter(task),
        f"# Benchtop Lab · `{task.name}`\n\n{lead}\n\n"
        f"A [LeRobot EnvHub](https://huggingface.co/docs/lerobot/envhub) environment for the SO-101 arm in "
        f"MuJoCo, exported from Benchtop Lab's `benchtop_sim` {version}. It runs without Benchtop Lab "
        "installed: the simulator is vendored in `_vendor/`.",
        "## At a glance\n\n"
        "| | |\n| --- | --- |\n"
        f"| Instruction | {_instruction(task)} |\n"
        f"| Stages | {', '.join(f'`{stage}`' for stage in task.stages)} |\n"
        f"| Episode limit | {task.episode_length} steps ({seconds:g} s at {fps} fps); ends on the first "
        "successful step |\n"
        f"| Control | Absolute joint position targets at {fps} fps (`{LEROBOT_SIM['semantics']}`) |\n"
        f"| Robot type | `{LEROBOT_SIM['robot_type']}` (datasets recorded with the sim robot carry it) |\n"
        "| Success | `info[\"is_success\"]` on every step; per-episode metrics in `info[\"metrics\"]` |",
        f"## The task\n\n{details}" if details else "",
        "## What LeRobot sees\n\n"
        "| Key | Shape | Type | Content |\n| --- | --- | --- | --- |\n"
        + "".join(
            f"| `observation.images.{camera}` | ({height}, {width}, 3) | uint8 | `{camera}` camera, RGB |\n"
            for camera in config.cameras
        )
        + "| `observation.state` | (6,) | float32 | Measured joint positions, in the action's units |\n"
        "| `action` | (6,) | float32 | Joint targets (below); beyond a limit they are clipped |",
        "### Action and state\n\n"
        "| # | Name | Range | Unit |\n| ---: | --- | --- | --- |\n"
        + "\n".join(
            f"| {index} | `{limit.name}.pos` | {limit.lerobot_min:.1f} to {limit.lerobot_max:.1f} | "
            f"{'degrees' if limit.unit == 'deg' else 'percent open (0 = closed)'} |"
            for index, limit in enumerate(JOINT_LIMITS)
        ),
        _metrics(task),
        "## Options\n\n"
        "Pass them as JSON in `--env.make_env_kwargs` (or `--robot.env.make_env_kwargs` for the sim robot), "
        """e.g. `'{"image_size": [96, 96], "cameras": ["front"]}'`.\n\n"""
        "| Option | Default | Meaning |\n| --- | --- | --- |\n"
        + "\n".join(
            f"| `{field.name}` | `{as_json(getattr(config, field.name))}` | {OPTION_HELP.get(field.name, '')} |"
            for field in dataclasses.fields(EnvConfig)
            if field.name != "fps"
        ),
        _commands(task.name),
        "## Requirements\n\n"
        "`requirements.txt` pins the versions this export was tested with:\n\n"
        + "\n".join(f"- `{name}=={pin}`" for name, pin in pins.items())
        + "\n\nRendering needs OpenGL; on a machine without a display set `MUJOCO_GL=egl` (or `osmesa`).",
        "## Licences\n\n"
        "The code (`env.py`, `_vendor/benchtop_sim`) is Apache-2.0 (`LICENSE`). The SO-101 model and meshes are "
        "from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101), "
        "unmodified, Apache-2.0; their licence and provenance are in "
        "`_vendor/benchtop_sim/assets/robotstudio_so101/`. See `NOTICE`.\n\n"
        "Generated by `benchtop_sim.envhub.export`; do not edit this folder by hand. "
        "`benchtop_export.json` lists the SHA-256 of every file.",
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def _metrics(task: Task) -> str:
    """The metrics table: the task's own, then those every Benchtop environment adds."""
    rows = "\n".join(
        f"| `{entry.name}` | {'task' if entry.source == 'task' else 'environment'} | {entry.description} |"
        for entry in describe_task(task.name).metrics
    )
    return (
        "## Metrics\n\n"
        'Every step\'s `info["metrics"]` holds these numbers for the episode so far (`time_to_success` only '
        'on the step that ends it), and `info["stage"]` the furthest stage reached. "Task" metrics are this '
        "task's own; \"environment\" metrics come with every Benchtop task. `lerobot-eval` summarises episodes by their success and does not report these; "
        "read them from the environment.\n\n"
        f"| Metric | Reported by | Meaning |\n| --- | --- | --- |\n{rows}"
    )


def _front_matter(task: Task) -> str:
    tags = "".join(f"  - {tag}\n" for tag in _TAGS)
    return (
        f"---\ntitle: Benchtop Lab {task.name} (SO-101, MuJoCo)\nlicense: apache-2.0\n"
        f"library_name: lerobot\ntags:\n{tags}---"
    )


def _instruction(task: Task) -> str:
    import numpy as np  # noqa: PLC0415 (only for the example instruction)

    return f"“{task.instruction(np.random.default_rng(0))}” (example; it may vary per episode)"


def as_json(value: object) -> str:
    """Show an `EnvConfig` default as the JSON a user passes in `--env.make_env_kwargs`."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, tuple):
        return "[" + ", ".join(as_json(item) for item in value) + "]"
    if isinstance(value, str):
        return f'"{value}"'
    return f"{value:g}" if isinstance(value, float) else str(value)


def _commands(task: str) -> str:
    folder = f"./envhub/{task}"
    return f"""## Use it

Install the requirements, then point LeRobot (0.7) at this folder. Loading an EnvHub folder runs its
`env.py`, so LeRobot asks for `trust_remote_code`.

```bash
pip install -r {folder}/requirements.txt
```

Evaluate a policy (prints the success rate with a 95% Wilson interval):

```bash
lerobot-eval \\
  --policy.path=<checkpoint>/pretrained_model \\
  --env.type=envhub --env.hub_path={folder} --env.trust_remote_code=true \\
  --eval.n_episodes=10 --eval.batch_size=1
```

Drive it as a simulated SO-101 follower, for example with a real leader arm:

```bash
lerobot-record \\
  --robot.type=sim --robot.env.type=envhub \\
  --robot.env.hub_path={folder} --robot.env.trust_remote_code=true \\
  --teleop.type=so101_leader --teleop.port=<port> \\
  --dataset.repo_id=<user>/{task}-demos --dataset.single_task="<instruction>" \\
  --dataset.fps=30 --dataset.reset_time_s=0 --dataset.push_to_hub=false
```"""
