# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The task card: an EnvHub export's `README.md`, generated from the task and the simulator's conventions."""

from __future__ import annotations

import dataclasses
import inspect
import re
import sys
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.env import EnvConfig
from benchtop_sim.so101 import JOINT_LIMITS, LEROBOT_SIM

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.task import Task

__all__ = ["OPTION_HELP", "as_json", "task_card"]

_REPO_REFERENCE: Final = re.compile(r" \((?:PLAN|ARCHITECTURE|ADR)[^)]*\)|\s*\(see the module docstring\)")
_TAGS: Final = ("lerobot", "envhub", "robotics", "simulation", "mujoco", "so101", "benchtop-lab")

OPTION_HELP: Final[Mapping[str, str]] = {
    "cameras": "Cameras to observe, in order; `[]` gives a state-only env (fastest)",
    "image_size": "`[height, width]` of every image, pixels",
    "episode_length": "Step limit; `null` uses the task's default",
    "environment_state": "Add `observation.environment_state` (privileged object poses)",
    "joint_noise": "Half-width of the uniform noise on the initial joints (degrees; gripper percent)",
    "camera_jitter_m": (
        "Half-width of the per-axis jitter of the scene cameras' positions (not the wrist camera), metres"
    ),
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
    fps = LEROBOT_SIM["fps"]
    if not isinstance(fps, int):  # pragma: no cover (the SO-101 convention is 30 fps)
        raise TypeError(f"LEROBOT_SIM['fps'] must be an int, got {fps!r}.")
    seconds = task.episode_length / fps
    lead, _, details = _task_doc(task).partition("\n\n")
    lead = _sentence(lead.removeprefix(f"`{task.name}`: "))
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
        '| Success | `info["is_success"]` on every step; per-episode metrics in `info["metrics"]` |',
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
        "## Options\n\n"
        "Pass them as JSON in `--env.make_env_kwargs` (or `--robot.env.make_env_kwargs` for the sim robot), "
        """e.g. `'{"image_size": [96, 96], "cameras": ["front"]}'`.\n\n"""
        "| Option | Default | Meaning |\n| --- | --- | --- |\n"
        + "\n".join(
            f"| `{field.name}` | `{as_json(getattr(config, field.name))}` "
            f"| {OPTION_HELP.get(field.name, '')} |"
            for field in dataclasses.fields(EnvConfig)
            if field.name != "fps"
        ),
        _commands(task.name),
        "## Requirements\n\n"
        "`requirements.txt` pins the versions this export was tested with:\n\n"
        + "\n".join(f"- `{name}=={pin}`" for name, pin in pins.items())
        + "\n\nRendering needs OpenGL; on a machine without a display set `MUJOCO_GL=egl` (or `osmesa`).",
        "## Licences\n\n"
        "The code (`env.py`, `_vendor/benchtop_sim`) is Apache-2.0 (`LICENSE`). The SO-101 model and meshes "
        "are from [MuJoCo Menagerie]"
        "(https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101), "
        "unmodified, Apache-2.0; their licence and provenance are in "
        "`_vendor/benchtop_sim/assets/robotstudio_so101/`. See `NOTICE`.\n\n"
        "Generated by `benchtop_sim.envhub.export`; do not edit this folder by hand. "
        "`benchtop_export.json` lists the SHA-256 of every file.",
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def _front_matter(task: Task) -> str:
    tags = "".join(f"  - {tag}\n" for tag in _TAGS)
    return (
        f"---\ntitle: Benchtop Lab {task.name} (SO-101, MuJoCo)\nlicense: apache-2.0\n"
        f"library_name: lerobot\ntags:\n{tags}---"
    )


def _task_doc(task: Task) -> str:
    """The task module's docstring (the fullest description of a task), else the class docstring."""
    module = sys.modules.get(type(task).__module__)
    doc = inspect.getdoc(module) if module is not None else None
    text = (doc or inspect.getdoc(type(task)) or f"The `{task.name}` task.").strip()
    # Cross-references into the planning docs mean nothing outside the repository.
    return _REPO_REFERENCE.sub("", text)


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _instruction(task: Task) -> str:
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
