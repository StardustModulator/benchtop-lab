# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The LeRobot commands guide never points LeRobot at something it could read as a Hub repository."""

from __future__ import annotations

import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "lerobot-commands.md"
TEXT = GUIDE.read_text(encoding="utf-8")
CODE = "\n".join(re.findall(r"```[^\n]*\n(.*?)```", TEXT, flags=re.DOTALL))


def _is_local(path: str) -> bool:
    return path.startswith(("./", "/", "<"))


def test_every_hub_path_in_a_command_is_unmistakably_local() -> None:
    paths = re.findall(r"hub_path=(\S+)", CODE)
    assert len(paths) >= 3
    assert [path for path in paths if not _is_local(path)] == []


def test_every_python_example_names_a_local_folder() -> None:
    paths = re.findall(r"""(?:export\('reach', |verify\(|make_hub_env\()["']([^"']+)["']""", CODE)
    assert len(paths) >= 3
    assert [path for path in paths if not _is_local(path)] == []


def test_every_recording_command_keeps_the_dataset_local() -> None:
    commands = [block for block in re.split(r"\n\s*\n", CODE) if "lerobot-record" in block]
    assert len(commands) == 2
    assert all("--dataset.push_to_hub=false" in command for command in commands)
