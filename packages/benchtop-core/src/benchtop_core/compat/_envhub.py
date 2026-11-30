# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Load a local EnvHub folder (such as a `benchtop_sim.envhub` export) the way `lerobot-eval` does."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import os

__all__ = ["HubEnvs", "make_hub_env"]

HubEnvs = dict[str, dict[int, Any]]
"""LeRobot's vector envs of an EnvHub folder, as `{suite: {task_id: vector_env}}`."""


def make_hub_env(
    path: str | os.PathLike[str],
    *,
    n_envs: int = 1,
    use_async_envs: bool = False,
    trust_remote_code: bool = False,
    **make_env_kwargs: object,
) -> HubEnvs:
    """Build the vector envs of a local EnvHub folder through LeRobot, as `lerobot-eval` builds them.

    This goes through `lerobot.envs.factory.make_env` with an `envhub` config, so the envs are LeRobot's
    own (`LocalVectorEnv`): observations come back canonical (`observation.images.<camera>`,
    `observation.state`, ...) and each env has a `descriptor` listing its features and conventions.

    Args:
        path: A local folder with an `env.py`, e.g. one written by `benchtop_sim.envhub.export`. Hub
            repository ids are refused here: loading one would download and run third-party code.
        n_envs: Environments per vector env.
        use_async_envs: Run each environment in its own worker process.
        trust_remote_code: Consent to run the folder's `env.py`, which LeRobot requires for any EnvHub env.
            Only pass `True` for a folder you made or trust.
        **make_env_kwargs: Options for the folder's `make_env` (`--env.make_env_kwargs` on the command line).

    Returns:
        `{suite: {task_id: vector_env}}`; close every vector env when done.

    Raises:
        FileNotFoundError: If `path` is not a folder with an `env.py`.
        PermissionError: If `trust_remote_code` is not `True`.
        ValueError: If the folder's path contains `:` or `n_envs` is not a positive integer.
    """
    folder = Path(path)
    if ":" in str(folder.absolute()):
        # LeRobot splits an EnvHub path at the first ":" (`repo_id:file.py`), so it would read this local
        # folder as a Hub repository id and download that repository's code instead.
        raise ValueError(
            f"{folder.absolute()} contains ':', which LeRobot reads as `<hub repo>:<file>`, so it would not "
            "load this local folder. Move or export the folder to a path without ':'."
        )
    if not (folder / "env.py").is_file():
        raise FileNotFoundError(
            f"{folder} is not a local EnvHub folder: it has no env.py. Export a task first, e.g. `python -c "
            "\"from benchtop_sim.envhub import export; export('reach', './envhub/reach')\"`."
        )
    if trust_remote_code is not True:
        raise PermissionError(
            f"Loading {folder} runs its env.py. If you made or trust this folder, pass "
            "trust_remote_code=True "
            "(on the command line: --env.trust_remote_code=true)."
        )
    if not _is_positive_int(n_envs):
        raise ValueError(f"make_hub_env: `n_envs` must be a positive integer, got {n_envs!r}.")

    from lerobot.envs.configs import HubEnvConfig  # noqa: PLC0415 (lazy: imports torch)
    from lerobot.envs.factory import make_env  # noqa: PLC0415

    config = HubEnvConfig(
        hub_path=str(folder.absolute()), trust_remote_code=True, make_env_kwargs=dict(make_env_kwargs)
    )
    envs: HubEnvs = make_env(config, n_envs=n_envs, use_async_envs=use_async_envs, trust_remote_code=True)
    return envs


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1
