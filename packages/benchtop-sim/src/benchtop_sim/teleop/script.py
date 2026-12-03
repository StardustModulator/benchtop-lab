# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted key events: the presses a person would type to solve `reach`, for tests, lessons and docs.

`reach_key_script` resets the environment for each seed, reads where the gripper tip starts and where the
target sphere is (`environment_state`), and writes the jog keys between them at the fine step (2 mm), framed
by the episode keys. Replayed by `benchtop teleop --keys-from`, it records one successful episode per seed
without a person at the keyboard, exactly as if the keys had been typed.

Examples:
    >>> from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
    >>> env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    >>> lines = reach_key_script(env, [0])
    >>> lines[:2], lines[-1]
    (['-', 'enter'], 'wait 90')
    >>> env.close()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.kinematics import arm_radians, so101_chain
from benchtop_sim.teleop.controller import STEP_LEVELS
from benchtop_sim.teleop.keys import keys_for_move

if TYPE_CHECKING:
    from collections.abc import Iterable

    from benchtop_sim.env import BenchtopEnv

__all__ = ["HOLD_STEPS", "reach_key_script"]

HOLD_STEPS: Final = 90
"""Idle steps after the last jog: the arm catches up, then holds for the task's 0.5 s (15 steps)."""
_FINE: Final = STEP_LEVELS[0].position_m


def reach_key_script(env: BenchtopEnv, seeds: Iterable[int]) -> list[str]:
    """Key-script lines (the `--keys-from` format) that touch the `reach` target, one episode per seed.

    Each episode: `-` (fine steps; the level persists, so only the first one changes it), `enter` (start),
    one jog key per line, then `wait 90`. The success ends the episode by itself, and the leftover idle steps
    of the `wait` pass in the ready state of the next seed.

    Args:
        env: A `reach` environment with `environment_state` on; it is reset once per seed.
        seeds: The seeds the recording will use, in order (`first_seed`, `first_seed + 1`, ...).

    Raises:
        ValueError: If `env` is not a `reach` environment with object poses.
    """
    if env.task_def.name != "reach" or not env.config.environment_state:
        raise ValueError("reach_key_script needs a `reach` environment with environment_state=True.")
    chain = so101_chain(env.model)
    lines: list[str] = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        tip = chain.fk(arm_radians(np.asarray(obs["agent_pos"], dtype=np.float64))).position
        target = np.asarray(obs["environment_state"], dtype=np.float64)[:3]
        lines.extend(
            ["-", "enter", *keys_for_move((target - tip).tolist(), step_m=_FINE), f"wait {HOLD_STEPS}"]
        )
    return lines
