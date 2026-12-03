# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop teleop --leader-port`: print the LeRobot commands that let a real SO-101 leader drive the task.

The command lines come from `benchtop_lab.teleop.leader`; this module checks the options, reads the task's
instruction and prints them (or `--json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.markup import escape

from benchtop_lab.demo.commands import _fail

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_lab.teleop.record import TeleopSettings

__all__ = ["instruction_of", "print_leader", "refuse_for_leader"]


def refuse_for_leader(task: str, given: dict[str, bool]) -> None:
    """Options that only `benchtop teleop`'s own recorder uses are an error with --leader-port."""
    used = [name for name, on in given.items() if on]
    if used:
        _fail(
            f"{', '.join(used)} {'does' if len(used) == 1 else 'do'} not apply with --leader-port.",
            cause="with a leader arm, LeRobot's lerobot-record does the recording, so these options would be "
            "silently ignored.",
            fix=f"benchtop teleop {task} --leader-port <port> --leader-id <id>   (without them)",
            code=2,
        )


def instruction_of(settings: TeleopSettings) -> str:
    """The instruction of the first seed (LeRobot's recorder stores one `single_task` for every episode)."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_sim import BenchtopEnv, EnvConfig, make_task  # noqa: PLC0415

    try:
        # Built once with the cameras to check their names (nothing renders until a reset), then state-only.
        BenchtopEnv(make_task(settings.task), EnvConfig(cameras=settings.cameras)).close()
        env = BenchtopEnv(make_task(settings.task), EnvConfig(cameras=(), region=settings.region))  # type: ignore[arg-type]
    except (ValueError, KeyError) as exc:
        raise BenchtopError(
            f"Cannot build the {settings.task!r} environment for the leader commands.",
            cause=str(exc).strip("'\""),
            fix=f"benchtop envs show {settings.task}",
        ) from exc
    try:
        env.reset(seed=settings.first_seed)
        return str(env.task_description)
    finally:
        env.close()


def print_leader(
    settings: TeleopSettings,
    root: Path,
    port: str,
    leader_id: str | None,
    console: Console,
    *,
    json_output: bool,
) -> None:
    """Check the leader options, then print the export, `lerobot-teleoperate` and `lerobot-record` lines."""
    from benchtop_lab.teleop.leader import (  # noqa: PLC0415
        LeaderRoute,
        export_command,
        record_command,
        shell,
        teleoperate_command,
    )

    if not leader_id:
        _fail(
            "--leader-port needs --leader-id: the id the leader arm was calibrated with.",
            cause="LeRobot loads the leader's calibration file by that id.",
            fix=f"benchtop teleop {settings.task} --leader-port {port} --leader-id <id>   "
            "(calibrate first: lerobot-calibrate --teleop.type=so101_leader "
            f"--teleop.port={port} --teleop.id=<id>)",
            code=2,
        )
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415

    try:
        instruction = instruction_of(settings)
    except BenchtopError as error:
        _fail(error.what, cause=error.cause, fix=error.fix)
    route = LeaderRoute(
        task=settings.task,
        port=port,
        leader_id=leader_id,
        export_dir=Path("envhub") / settings.task,
        dataset_root=root,
        repo_id=settings.repo_id,
        instruction=instruction,
        episodes=settings.episodes,
        episode_seconds=settings.episode_seconds,
        image_size=settings.image_size,
        cameras=settings.cameras,
        region=settings.region,
    )
    commands = {
        "export": shell(export_command(route)),
        "teleoperate": shell(teleoperate_command(route)),
        "record": shell(record_command(route)),
    }
    if json_output:
        typer.echo(json.dumps(commands, indent=2))
        return
    console.print(f"[accent]benchtop teleop[/accent] · {escape(settings.task)} · leader arm", soft_wrap=True)
    console.print(
        "  [muted]LeRobot reads the leader and drives the simulation; nothing here moves a real arm.[/muted]",
        soft_wrap=True,
    )
    steps = (
        ("1. Export the task once", commands["export"]),
        ("2. Try it (Ctrl-C to stop)", commands["teleoperate"]),
        ("3. Record", commands["record"]),
    )
    for title, command in steps:
        console.print(f"\n  {title}", soft_wrap=True)
        console.print(f"  {escape(command)}", soft_wrap=True, highlight=False)
