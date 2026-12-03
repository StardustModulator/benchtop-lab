# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The leader-arm route, checked against LeRobot itself without a leader arm.

1. The commands `benchtop teleop --leader-port` prints parse with LeRobot's own config classes
   (`RecordConfig`, `TeleoperateConfig`): every flag exists, and the leader becomes an `so101_leader`.
2. The same commands run for real on an exported task, with only the `--teleop.*` flags swapped for the
   scripted-key plugin (`tests/plugins/benchtop_scripted_keys`), since CI has no leader arm.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchtop_core.compat import open_dataset
from benchtop_lab.teleop.leader import LeaderRoute, record_command, teleoperate_command
from benchtop_sim.envhub import export as export_task

pytestmark = pytest.mark.slow

PLUGINS = Path(__file__).parent / "plugins"
BIN = Path(sys.executable).parent
_GL = {"MUJOCO_GL": "egl"} if sys.platform == "linux" and not os.environ.get("MUJOCO_GL") else {}
STEPS = 8
SCRIPTED = [
    "--teleop.type=benchtop_scripted_keys",
    "--teleop.discover_packages_path=benchtop_scripted_keys",
    "--teleop.keys=qqww..",
]


def route(export_dir: Path, root: Path) -> LeaderRoute:
    return LeaderRoute(
        task="reach",
        port="/dev/ttyACM0",
        leader_id="my_leader",
        export_dir=export_dir,
        dataset_root=root,
        repo_id="local/reach-leader",
        instruction="Touch the red sphere with the gripper tip and hold it there.",
        episodes=1,
        episode_seconds=STEPS / 30,
        image_size=(32, 32),
    )


def scripted(command: list[str]) -> list[str]:
    """The command with the leader's `--teleop.*` flags replaced by the scripted-key plugin's."""
    return [arg for arg in command if not arg.startswith("--teleop.")] + SCRIPTED


def run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        **_GL,
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(cwd / "hf-home"),
        "HF_LEROBOT_HOME": str(cwd / "lerobot-home"),
        "PYTHONPATH": os.pathsep.join(filter(None, [str(PLUGINS), os.environ.get("PYTHONPATH")])),
    }
    result = subprocess.run(
        [str(BIN / command[0]), *command[1:]],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, f"{command[0]} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    return result


def test_printed_commands_parse_as_lerobot_configs(tmp_path: Path) -> None:
    import draccus
    from lerobot.scripts.lerobot_record import RecordConfig
    from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig

    leader = route(Path("envhub/reach"), tmp_path / "data")
    record = draccus.parse(RecordConfig, args=record_command(leader)[1:])
    assert type(record.teleop).__name__ == "SOLeaderTeleopConfig"
    assert (record.teleop.port, record.teleop.id) == ("/dev/ttyACM0", "my_leader")
    assert record.robot.type == "sim"
    assert record.robot.env.hub_path == "./envhub/reach"
    assert record.robot.env.trust_remote_code is True
    assert record.robot.env.make_env_kwargs == {"image_size": [32, 32], "episode_length": STEPS}
    assert record.dataset.push_to_hub is False
    assert record.dataset.no_stamp is True
    assert record.dataset.fps == 30
    teleoperate = draccus.parse(TeleoperateConfig, args=teleoperate_command(leader, seconds=1)[1:])
    assert type(teleoperate.teleop).__name__ == "SOLeaderTeleopConfig"
    assert teleoperate.fps == 30
    assert teleoperate.teleop_time_s == 1


@pytest.fixture(scope="module")
def export(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return export_task("reach", tmp_path_factory.mktemp("envhub") / "reach").path


def test_the_record_command_records_with_the_sim_robot(export: Path, tmp_path: Path) -> None:
    root = tmp_path / "data"
    run(scripted(record_command(route(export, root))), tmp_path)
    dataset = open_dataset(root)
    assert dataset.info.robot_type == "so_follower"
    assert dataset.info.total_episodes == 1
    assert dataset.episodes[0].length == STEPS
    assert dataset.episodes[0].tasks == ("Touch the red sphere with the gripper tip and hold it there.",)


def test_the_teleoperate_command_drives_the_sim_robot(export: Path, tmp_path: Path) -> None:
    result = run(scripted(teleoperate_command(route(export, tmp_path / "unused"), seconds=1)), tmp_path)
    assert "Traceback" not in result.stderr
