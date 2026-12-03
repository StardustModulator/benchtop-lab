# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The leader-arm route: the command builders and `benchtop teleop --leader-port` (no hardware needed)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchtop_lab.cli import app
from benchtop_lab.teleop.leader import LeaderRoute, export_command, record_command, shell, teleoperate_command

runner = CliRunner()


def route(**changes: object) -> LeaderRoute:
    values: dict[str, object] = {
        "task": "reach",
        "port": "/dev/ttyACM0",
        "leader_id": "my_leader",
        "export_dir": Path("envhub/reach"),
        "dataset_root": Path("outputs/benchtop/teleop/reach"),
        "repo_id": "local/reach-teleop",
        "instruction": "Touch the red sphere with the gripper tip and hold it there.",
    }
    values.update(changes)
    return LeaderRoute(**values)  # type: ignore[arg-type]


def flags(command: list[str]) -> dict[str, str]:
    return dict(arg.removeprefix("--").split("=", 1) for arg in command[1:])


def test_robot_and_teleop_flags_load_the_export_as_an_so101_follower() -> None:
    options = flags(["x", *route().robot_flags(), *route().teleop_flags()])
    assert options == {
        "robot.type": "sim",
        "robot.env.type": "envhub",
        "robot.env.hub_path": "./envhub/reach",
        "robot.env.trust_remote_code": "true",
        "robot.env.make_env_kwargs": '{"image_size": [128, 128], "episode_length": 1800}',
        "teleop.type": "so101_leader",
        "teleop.port": "/dev/ttyACM0",
        "teleop.id": "my_leader",
    }


@pytest.mark.parametrize(
    ("folder", "shown"),
    [
        (Path("envhub/reach"), "./envhub/reach"),  # a bare name would be read as a Hub repository
        (Path("./envhub/reach"), "./envhub/reach"),
        (Path("../shared/reach"), "../shared/reach"),
        (Path("/data/envhub/reach"), "/data/envhub/reach"),
    ],
)
def test_the_export_folder_is_always_a_local_path(folder: Path, shown: str) -> None:
    assert flags(["x", *route(export_dir=folder).robot_flags()])["robot.env.hub_path"] == shown


def test_record_command_never_uploads_and_matches_the_simulator() -> None:
    command = record_command(route(episodes=3, episode_seconds=20.0, image_size=(96, 64)))
    assert command[0] == "lerobot-record"
    options = flags(command)
    assert options["dataset.push_to_hub"] == "false"
    assert options["dataset.no_stamp"] == "true"
    assert options["dataset.fps"] == "30"
    assert options["dataset.reset_time_s"] == "0"
    assert options["dataset.num_episodes"] == "3"
    assert options["dataset.episode_time_s"] == "40"  # wall clock: the simulator's 600 steps end it
    assert options["dataset.root"] == "outputs/benchtop/teleop/reach"
    assert json.loads(options["robot.env.make_env_kwargs"]) == {"image_size": [96, 64], "episode_length": 600}
    assert options["play_sounds"] == "false"
    # One shell line, with the instruction quoted as a single argument.
    assert shlex.split(shell(command)) == command


def test_wall_clock_limit_leaves_the_simulator_in_charge() -> None:
    from benchtop_lab.teleop.leader import wall_clock_limit

    assert wall_clock_limit(60.0) == 120.0
    assert wall_clock_limit(2.0) == 12.0


def test_teleoperate_command_runs_at_the_simulator_rate() -> None:
    command = teleoperate_command(route())
    assert command[0] == "lerobot-teleoperate"
    assert flags(command)["fps"] == "30"
    assert "teleop_time_s" not in flags(command)
    assert flags(teleoperate_command(route(), seconds=2.5))["teleop_time_s"] == "2.5"
    assert export_command(route()) == ["benchtop", "envs", "export", "reach", "--out", "envhub/reach"]


def test_cli_prints_the_three_commands() -> None:
    result = runner.invoke(
        app,
        ["teleop", "reach", "--leader-port", "/dev/ttyACM0", "--leader-id", "arm1"],
        env={"COLUMNS": "400"},
    )
    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines()]
    assert "benchtop envs export reach --out envhub/reach" in lines
    teleoperate = next(line for line in lines if line.startswith("lerobot-teleoperate"))
    record = next(line for line in lines if line.startswith("lerobot-record"))
    assert "--teleop.id=arm1" in teleoperate
    assert "'--dataset.single_task=Touch the red sphere with the gripper tip and hold it there.'" in record
    assert "nothing here moves a real arm" in result.output
    assert "--dataset.root=outputs/benchtop/teleop/reach-leader" in record
    assert "--dataset.repo_id=local/reach-leader" in record


def test_cli_leader_json_and_the_missing_id() -> None:
    result = runner.invoke(
        app, ["teleop", "sort", "--leader-port", "COM3", "--leader-id", "a", "--episodes", "2", "--json"]
    )
    assert result.exit_code == 0, result.output
    commands = json.loads(result.stdout)
    assert set(commands) == {"export", "teleoperate", "record"}
    assert "--dataset.num_episodes=2" in commands["record"]
    assert "--teleop.port=COM3" in commands["teleoperate"]
    assert "--dataset.single_task=" in commands["record"]
    missing = runner.invoke(app, ["teleop", "reach", "--leader-port", "/dev/ttyACM0"])
    assert missing.exit_code == 2
    assert "lerobot-calibrate --teleop.type=so101_leader" in missing.output


def test_leader_route_carries_cameras_and_region() -> None:
    result = runner.invoke(
        app,
        [
            "teleop",
            "reach",
            "--leader-port",
            "p",
            "--leader-id",
            "a",
            "--cameras",
            "front",
            "--region",
            "extrapolation",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    record = shlex.split(json.loads(result.stdout)["record"])
    kwargs = json.loads(flags(record)["robot.env.make_env_kwargs"])
    assert kwargs["cameras"] == ["front"]
    assert kwargs["region"] == "extrapolation"


def test_leader_route_errors_are_clear() -> None:
    bad_region = runner.invoke(
        app, ["teleop", "reach", "--leader-port", "p", "--leader-id", "a", "--region", "moon"]
    )
    assert bad_region.exit_code == 1
    assert "Cannot build the 'reach' environment" in bad_region.output
    assert "Traceback" not in bad_region.output
    bad_camera = runner.invoke(
        app, ["teleop", "reach", "--leader-port", "p", "--leader-id", "a", "--cameras", "top"]
    )
    assert bad_camera.exit_code == 1
    ignored = runner.invoke(
        app,
        ["teleop", "reach", "--leader-port", "p", "--leader-id", "a", "--keep-failures", "--first-seed", "3"],
    )
    assert ignored.exit_code == 2
    assert "--keep-failures, --first-seed do not apply with --leader-port" in ignored.output
