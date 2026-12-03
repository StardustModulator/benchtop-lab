# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The leader-arm route: drive a Benchtop simulation with a real SO-101 leader through LeRobot's own commands.

A leader arm is the passive arm you move by hand; LeRobot reads its joints (`--teleop.type=so101_leader`) and
sends them as absolute joint targets, which is exactly the action a Benchtop simulation takes. So no Benchtop
code runs in the loop: the task is exported for EnvHub (`benchtop envs export`), and LeRobot's sim robot
(`--robot.type=sim`) loads the export. These functions build the exact command lines; `benchtop teleop
--leader-port` prints them. Nothing here moves a real arm: the leader only reports where it is.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

__all__ = [
    "LeaderRoute",
    "export_command",
    "record_command",
    "shell",
    "teleoperate_command",
    "wall_clock_limit",
]

FPS: Final = 30
DEFAULT_CAMERAS: Final = ("front", "wrist")
"""The cameras an EnvHub export observes unless told otherwise."""


@dataclass(frozen=True, slots=True)
class LeaderRoute:
    """What the leader-arm commands need.

    Attributes:
        task: Task name, e.g. `reach`.
        port: The leader's serial port (find it with `lerobot-find-port`), e.g. `/dev/ttyACM0`.
        leader_id: The `id` the leader was calibrated with (`lerobot-calibrate --teleop.id=...`).
        export_dir: Where the EnvHub export of the task lives (`benchtop envs export <task> --out ...`).
        dataset_root: Where `lerobot-record` writes the dataset.
        repo_id: The dataset's LeRobot `repo_id`.
        episodes: Episodes to record.
        episode_seconds: Longest episode, seconds of simulation (the task's own success ends one sooner).
        instruction: The task instruction stored with every frame.
        image_size: `(height, width)` of the simulated cameras.
        cameras: The simulated cameras, in order.
        region: Where episodes start (`in_distribution` or `extrapolation`).
    """

    task: str
    port: str
    leader_id: str
    export_dir: Path
    dataset_root: Path
    repo_id: str
    instruction: str
    episodes: int = 5
    episode_seconds: float = 60.0
    image_size: tuple[int, int] = (128, 128)
    cameras: tuple[str, ...] = DEFAULT_CAMERAS
    region: str = "in_distribution"

    def robot_flags(self) -> list[str]:
        """The `--robot.*` flags that load the exported task as LeRobot's sim robot."""
        height, width = self.image_size
        kwargs: dict[str, object] = {
            "image_size": [height, width],
            "episode_length": round(self.episode_seconds * FPS),
        }
        if self.cameras != DEFAULT_CAMERAS:  # the export's defaults are left out to keep the line short
            kwargs["cameras"] = list(self.cameras)
        if self.region != "in_distribution":
            kwargs["region"] = self.region
        return [
            "--robot.type=sim",
            "--robot.env.type=envhub",
            f"--robot.env.hub_path={_local(self.export_dir)}",
            "--robot.env.trust_remote_code=true",
            f"--robot.env.make_env_kwargs={json.dumps(kwargs, separators=(', ', ': '))}",
        ]

    def teleop_flags(self) -> list[str]:
        """The `--teleop.*` flags of the SO-101 leader."""
        return ["--teleop.type=so101_leader", f"--teleop.port={self.port}", f"--teleop.id={self.leader_id}"]


def _local(path: Path) -> str:
    """A relative folder as `./name`: LeRobot reads a bare `name` as a Hugging Face Hub repository."""
    text = path.as_posix()
    if path.is_absolute() or text.startswith(("./", "../")):
        return text
    return f"./{text}"


def export_command(route: LeaderRoute) -> list[str]:
    """`benchtop envs export <task> --out <dir>`: the EnvHub folder the sim robot loads."""
    return ["benchtop", "envs", "export", route.task, "--out", route.export_dir.as_posix()]


def teleoperate_command(route: LeaderRoute, *, seconds: float | None = None) -> list[str]:
    """`lerobot-teleoperate`: move the leader, watch the simulated follower; nothing is recorded.

    Args:
        route: The task, the leader and the export.
        seconds: Stop after this long (`--teleop_time_s`); `None` runs until Ctrl-C.
    """
    command = ["lerobot-teleoperate", *route.robot_flags(), *route.teleop_flags(), f"--fps={FPS}"]
    if seconds is not None:
        command.append(f"--teleop_time_s={seconds:g}")
    return command


def record_command(route: LeaderRoute) -> list[str]:
    """`lerobot-record`: a LeRobotDataset v3 of the simulation driven by the leader (never uploaded).

    `--dataset.no_stamp=true` keeps the `repo_id` as given (LeRobot otherwise appends the date and time), so
    the dataset can be found and trained under the name printed here.
    """
    return [
        "lerobot-record",
        *route.robot_flags(),
        *route.teleop_flags(),
        f"--dataset.repo_id={route.repo_id}",
        f"--dataset.root={route.dataset_root.as_posix()}",
        f"--dataset.single_task={route.instruction}",
        f"--dataset.fps={FPS}",
        f"--dataset.num_episodes={route.episodes}",
        f"--dataset.episode_time_s={wall_clock_limit(route.episode_seconds):g}",
        "--dataset.reset_time_s=0",
        "--dataset.push_to_hub=false",
        "--dataset.no_stamp=true",
        "--play_sounds=false",
    ]


def wall_clock_limit(episode_seconds: float) -> float:
    """LeRobot's wall-clock episode limit: a safety net well past the simulator's own step limit.

    `lerobot-record` times episodes by the wall clock, while the simulation counts control steps; a slow
    machine (cameras rendered on the CPU) steps below 30 per second, so an equal wall-clock limit would cut
    episodes short. The simulation's `episode_length` is the real limit; this one only catches a stall.
    """
    return max(2 * episode_seconds, episode_seconds + 10)


def shell(command: list[str]) -> str:
    """A command as one copy-pasteable shell line."""
    return shlex.join(command)
