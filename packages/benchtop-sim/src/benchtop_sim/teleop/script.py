# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted key events: the presses a person would type to solve `reach` or `pick_place` (tests, lessons).

`reach_key_script` resets the environment for each seed, reads where the gripper tip starts and where the
target sphere is (`environment_state`), and writes the jog keys between them at the fine step (2 mm), framed
by the episode keys. Replayed by `benchtop teleop --keys-from`, it records one successful episode per seed
without a person at the keyboard, exactly as if the keys had been typed.

`pick_place_key_script` does the same for `pick_place` at the normal step, the way a person would: one
attempt per seed, each replayed through the teleop controller first so that a failed attempt is discarded
(`x`), with an optional pause after Enter on some seeds. The P2 lesson's teleoperation numbers come from it.

Examples:
    >>> from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
    >>> env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    >>> lines = reach_key_script(env, [0])
    >>> lines[:2], lines[-1]
    (['-', 'enter'], 'wait 90')
    >>> env.close()
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from benchtop_sim.kinematics import arm_radians, so101_chain
from benchtop_sim.teleop.controller import STEP_LEVELS, CartesianTeleop
from benchtop_sim.teleop.keys import KEYMAP, Jog, keys_for_move

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv

__all__ = ["HOLD_STEPS", "PAUSE_STEPS", "pick_place_key_script", "reach_key_script"]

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


PAUSE_STEPS: Final = 45
"""Steps a scripted person holds still after pressing Enter, when `pick_place_key_script` pauses (1.5 s)."""
_NORMAL: Final = STEP_LEVELS[1]
_ABOVE_M: Final = 0.06
"""How far above the cube's centre the tip goes before it descends, metres."""
_LIFT_M: Final = 0.07
_LOWER_M: Final = 0.03
_TILT_PRESSES: Final = 9
_GRIP_PRESSES: Final = 10
_RELEASE_PRESSES: Final = 6
_TAIL_STEPS: Final = 60


def pick_place_key_script(
    env: BenchtopEnv,
    episodes: int,
    *,
    first_seed: int = 0,
    pause_every: int = 0,
    pause_steps: int = PAUSE_STEPS,
    max_attempts: int | None = None,
) -> list[str]:
    """Key-script lines that imitate a person solving `pick_place` until `episodes` attempts succeed.

    One attempt per seed, from `first_seed` on, at the normal step (5 mm, 5°, 10 %): open the gripper, tilt
    the tip down, go 6 cm above the cube, roll the wrist until the jaws are square to the cube's faces, go
    down, close, lift, carry over the box, lower, open. Each attempt is replayed first through the same
    controller (`CartesianTeleop`) and environment, one line per control step as `benchtop teleop
    --keys-from` replays it; an attempt that does not succeed is followed by `x` (discard), as a person
    would discard it, so the recording moves on to the next seed. On every seed divisible by `pause_every`
    the scripted person holds still for `pause_steps` after Enter, as if finding the cube on screen (the
    dataset doctor's D4 finds those idle starts). `#` comment lines say what each seed did.

    Args:
        env: A `pick_place` environment with `environment_state` on and no cameras (it is reset per seed).
        episodes: Successful attempts to script.
        first_seed: The recording's `--first-seed`.
        pause_every: Pause on seeds divisible by this (0: never).
        pause_steps: Length of a pause, control steps.
        max_attempts: Most seeds to try (default: `2 × episodes + 10`, `benchtop demo`'s rule).

    Returns:
        The lines, for a file given to `benchtop teleop pick_place --keys-from`.

    Raises:
        ValueError: If `env` is not a `pick_place` environment with object poses, an argument is out of
            range, an attempt would outlast the environment's step limit, or too few attempts succeed.
    """
    if env.task_def.name != "pick_place" or not env.config.environment_state:
        raise ValueError(
            "pick_place_key_script needs a `pick_place` environment with environment_state=True."
        )
    if episodes < 1 or first_seed < 0 or pause_every < 0 or pause_steps < 0:
        raise ValueError(
            "pick_place_key_script: `episodes` must be at least 1 and `first_seed`, `pause_every` and "
            "`pause_steps` at least 0."
        )
    attempts = 2 * episodes + 10 if max_attempts is None else max_attempts
    if attempts < episodes:
        raise ValueError(
            f"pick_place_key_script: `max_attempts` ({attempts}) must be at least `episodes` ({episodes})."
        )
    chain = so101_chain(env.model)
    lines = [
        "# pick_place by keyboard, imitating a person: one attempt per seed, failed attempts discarded"
        + (
            f", a {pause_steps}-step pause after Enter on seeds divisible by {pause_every}"
            if pause_every
            else ""
        )
    ]
    saved = 0
    for seed in range(first_seed, first_seed + attempts):
        pause = pause_steps if pause_every and seed % pause_every == 0 else 0
        teleop = CartesianTeleop(chain)
        obs, info = env.reset(seed=seed)
        teleop.reset(obs, info)
        tip = np.asarray(teleop.status.command.position, dtype=np.float64)
        attempt = _pick_place_attempt(obs, tip, pause)
        success = _succeeds(env, CartesianTeleop(chain), seed, attempt)
        lines += [f"# seed {seed}: {'succeeds' if success else 'fails, discarded'}", *attempt]
        if not success:
            lines.append("x")
            continue
        saved += 1
        if saved == episodes:
            return lines
    raise ValueError(
        f"pick_place_key_script: only {saved} of {attempts} attempts from seed {first_seed} succeed; "
        f"{episodes} were asked for (raise max_attempts)."
    )


def _yaw(quaternion: npt.NDArray[np.float64]) -> float:
    w, x, y, z = (float(v) for v in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _pick_place_attempt(obs: Mapping[str, Any], tip: npt.NDArray[np.float64], pause: int) -> list[str]:
    """One attempt's key lines (see `pick_place_key_script`)."""
    state = np.asarray(obs["environment_state"], dtype=np.float64)
    cube, cube_quat, box = state[0:3], state[3:7], state[7:10]
    step = _NORMAL.position_m
    lines = ["enter", *([f"wait {pause}"] if pause else [])]
    lines += ["o"] * _GRIP_PRESSES + ["t"] * _TILT_PRESSES
    lines += keys_for_move((cube + np.array([0.0, 0.0, _ABOVE_M]) - tip).tolist(), step_m=step)
    # Square the jaws to the cube: its yaw relative to the arm's heading, folded into ±45° (a cube is the
    # same every 90°), in whole roll presses.
    heading = math.atan2(float(cube[1]), float(cube[0]))
    relative = (_yaw(cube_quat) - heading + math.pi / 4) % (math.pi / 2) - math.pi / 4
    turns = round(relative / _NORMAL.angle_rad)
    lines += ["q" if turns > 0 else "e"] * abs(turns) + ["wait 10"]
    lines += keys_for_move((0.0, 0.0, -_ABOVE_M), step_m=step)
    lines += ["wait 15", *["c"] * _GRIP_PRESSES, "wait 15"]
    lines += keys_for_move((0.0, 0.0, _LIFT_M), step_m=step)
    lines += keys_for_move((*(box[:2] - cube[:2]).tolist(), 0.0), step_m=step)
    lines += ["wait 10", *keys_for_move((0.0, 0.0, -_LOWER_M), step_m=step), "wait 10"]
    lines += ["o"] * _RELEASE_PRESSES + [f"wait {_TAIL_STEPS}"]
    return lines


def _succeeds(env: BenchtopEnv, teleop: CartesianTeleop, seed: int, lines: Sequence[str]) -> bool:
    """Replay key lines as `benchtop teleop` does: one line per control step; the arm moves once recording.

    Raises:
        ValueError: If the attempt is longer than the environment's step limit, so the check would stop
            sooner than `benchtop teleop`'s longer limit.
    """
    obs, info = env.reset(seed=seed)
    teleop.reset(obs, info)
    recording = False
    for line in lines:
        words = line.split()
        keys, steps = ([], int(words[1])) if words[0] == "wait" else (words, 1)
        for _ in range(steps):
            for key in keys:
                action = KEYMAP[key]
                if action == "episode":
                    recording = True
                elif isinstance(action, Jog) and recording:
                    teleop.press(action)
            if not recording:
                continue
            obs, _, terminated, truncated, info = env.step(teleop.act(obs, info))
            if terminated:
                return bool(info.get("is_success", False))
            if truncated:
                raise ValueError(
                    f"pick_place_key_script: the attempt on seed {seed} outlasts the environment's step "
                    "limit; build it with a longer EnvConfig(episode_length=...)."
                )
    return False
