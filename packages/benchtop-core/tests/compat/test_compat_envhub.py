# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`compat.make_hub_env` refuses what it should before LeRobot runs any code.

The happy path is in `test_lerobot_contract.py` (a toy folder) and `tests/test_lerobot_envhub_contract.py` (a
real export).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from benchtop_core.compat import make_hub_env

if TYPE_CHECKING:
    from pathlib import Path


def test_a_folder_without_env_py_is_not_an_envhub_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no env\.py.*export\('reach'"):
        make_hub_env(tmp_path, trust_remote_code=True)


def test_a_hub_repository_id_is_not_a_local_folder() -> None:
    with pytest.raises(FileNotFoundError, match="not a local EnvHub folder"):
        make_hub_env("lerobot/so101-tabletop-mujoco", trust_remote_code=True)


@pytest.mark.parametrize("trust", [False, "yes", 1])
def test_running_env_py_needs_explicit_trust(tmp_path: Path, trust: object) -> None:
    (tmp_path / "env.py").write_text("raise SystemExit('must not run')\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="trust_remote_code=True"):
        make_hub_env(tmp_path, trust_remote_code=trust)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_envs", [0, -2, True, 2.0])
def test_n_envs_must_be_a_positive_integer(tmp_path: Path, n_envs: object) -> None:
    (tmp_path / "env.py").write_text("raise SystemExit('must not run')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="n_envs"):
        make_hub_env(tmp_path, n_envs=n_envs, trust_remote_code=True)  # type: ignore[arg-type]


def test_a_folder_whose_path_has_a_colon_is_refused(tmp_path: Path) -> None:
    # LeRobot reads `a:b` as `<hub repo>:<file>`, so it would look this folder up on the Hub instead.
    folder = tmp_path / "runs" / "2026-11-30T10:00" / "reach"
    folder.mkdir(parents=True)
    (folder / "env.py").write_text("raise SystemExit('must not run')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains ':'"):
        make_hub_env(folder, trust_remote_code=True)
