# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""LeRobot EnvHub entry point of an exported Benchtop Lab task (copied as `env.py`; do not edit the copy).

`benchtop_sim.envhub.export` copies this file, unchanged, to `env.py` in the export folder, next to
`benchtop_export.json` (which names the task) and `_vendor/benchtop_sim` (a copy of the simulator), so the
folder runs without Benchtop Lab installed: only `requirements.txt` (MuJoCo, Gymnasium, NumPy) is needed.

LeRobot imports it with `--env.type=envhub --env.hub_path=<folder> --env.trust_remote_code=true` and calls
`make_env`; options go in `--env.make_env_kwargs` as JSON, for example
`'{"image_size": [96, 96], "cameras": ["front"]}'`. The accepted options are the fields of
`benchtop_sim.EnvConfig` except `fps` (the SO-101 runs at 30 fps, which `LEROBOT_SIM` declares).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import sys
import warnings
from typing import TYPE_CHECKING, Any, Final

import gymnasium as gym

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from benchtop_sim.env import BenchtopEnv

__all__ = ["LEROBOT_SIM", "MANIFEST_NAME", "TASK", "make_env"]

MANIFEST_NAME: Final = "benchtop_export.json"
_HERE: Final = os.path.dirname(os.path.abspath(__file__))


def _read_manifest(folder: str) -> dict[str, Any]:
    path = os.path.join(folder, MANIFEST_NAME)
    try:
        with open(path, encoding="utf-8") as stream:
            manifest: dict[str, Any] = json.load(stream)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} is missing, so this EnvHub folder does not say which task it runs. Export the folder "
            "again with `benchtop_sim.envhub.export(<task>, <folder>)` instead of copying `env.py` alone."
        ) from None
    return manifest


def _runtime(folder: str, version: str, *, announce: bool = False) -> ModuleType:
    """Import `benchtop_sim`, preferring the copy vendored in `folder`.

    With `announce`, warn when another copy of the same version was imported first and is used instead.
    """
    vendor = os.path.join(folder, "_vendor")
    if os.path.isdir(vendor) and vendor not in sys.path:
        sys.path.insert(0, vendor)
    import benchtop_sim  # noqa: PLC0415 (after the vendored copy is on the path)

    if benchtop_sim.__version__ != version:
        raise ImportError(
            f"This EnvHub folder was exported with benchtop_sim {version}, but benchtop_sim "
            f"{benchtop_sim.__version__} from {os.path.dirname(benchtop_sim.__file__)} was already imported in "
            "this process. Load the folder in a fresh process, or export it again with the installed version."
        )
    location = os.path.realpath(os.path.dirname(benchtop_sim.__file__))
    if announce and not location.startswith(os.path.realpath(vendor) + os.sep):
        warnings.warn(
            f"Using the benchtop_sim {version} already imported from {location} instead of the copy in {vendor}.",
            stacklevel=2,
        )
    return benchtop_sim


_MANIFEST: Final = _read_manifest(_HERE)
TASK: Final[str] = _MANIFEST["task"]
_SIM: Final = _runtime(_HERE, _MANIFEST["benchtop_sim_version"], announce=True)

# LeRobot reads these conventions of the sim robot from the module; values are plain lists, not tuples.
LEROBOT_SIM: Final[dict[str, Any]] = {
    key: list(value) if isinstance(value, tuple) else value for key, value in _SIM.LEROBOT_SIM.items()
}

# `fps` is fixed: LeRobot's sim robot reads the control rate from `LEROBOT_SIM`, not from the env.
_OPTIONS: Final = tuple(field.name for field in dataclasses.fields(_SIM.EnvConfig) if field.name != "fps")


def _check_options(options: dict[str, Any]) -> None:
    unknown = sorted(set(options) - set(_OPTIONS))
    if unknown:
        raise TypeError(
            f"make_env got unknown option(s) {unknown} for the Benchtop {TASK!r} task; accepted options are "
            f"{list(_OPTIONS)} (pass them as JSON in --env.make_env_kwargs)."
        )
    # Build one configuration here, so a bad value fails in this process instead of in every worker.
    _SIM.EnvConfig(**options)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _make_one(folder: str, version: str, task: str, options: dict[str, Any]) -> BenchtopEnv:
    """Build one environment; a top-level function so worker processes can rebuild it from a pickle."""
    sim = _runtime(folder, version)
    env: BenchtopEnv = sim.BenchtopEnv(sim.make_task(task), sim.EnvConfig(**options), render_mode="rgb_array")
    return env


def make_env(
    n_envs: int = 1, use_async_envs: bool = False, cfg: object = None, **options: Any
) -> dict[str, dict[int, gym.vector.VectorEnv[Any, Any, Any]]]:
    """Return `{task: {0: vector_env}}` with `n_envs` copies of the exported task (LeRobot's EnvHub contract).

    Args:
        n_envs: Number of environments in the vector env.
        use_async_envs: Build a `gymnasium.vector.AsyncVectorEnv` (one process per env) instead of a
            `SyncVectorEnv`.
        cfg: A provider config LeRobot passes to some EnvHub repositories; this one takes none.
        **options: `benchtop_sim.EnvConfig` fields except `fps`, e.g. `cameras`, `image_size`,
            `episode_length`, `environment_state`, `region`.

    Raises:
        TypeError: If an option is unknown or `cfg` is given.
        ValueError: If `n_envs` is not a positive integer or an option has a bad value.
    """
    if cfg is not None:
        raise TypeError(f"The Benchtop {TASK!r} EnvHub env takes no `cfg`; pass options as keyword arguments.")
    if not _is_positive_int(n_envs):
        raise ValueError(f"make_env: `n_envs` must be a positive integer, got {n_envs!r}.")
    _check_options(options)
    factory: Callable[[], BenchtopEnv] = functools.partial(
        _make_one, _HERE, _MANIFEST["benchtop_sim_version"], TASK, dict(options)
    )
    vector = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {TASK: {0: vector([factory] * n_envs)}}
