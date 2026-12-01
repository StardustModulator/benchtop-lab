# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted experts for the SO-101 tasks.

An expert is a finite-state machine. It plans Cartesian waypoints for the gripper and tracks them with
inverse kinematics, opening and closing the gripper along the way. It reads only what a state-based policy
reads: `agent_pos` and `environment_state` (object poses, ADR-005). It does not read the simulator. The
oracles in `benchtop_sim.oracles` do read the simulator; they prove a task can be solved, and they are not
these experts.

`make_expert` builds the expert for an environment. The environment must be created with
`EnvConfig(environment_state=True)`.

Examples:
    >>> from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
    >>> from benchtop_sim.experts import make_expert
    >>> env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    >>> expert = make_expert(env)
    >>> obs, info = env.reset(seed=0)
    >>> expert.reset(obs, info)
    >>> expert.act(obs, info).shape
    (6,)
    >>> env.close()
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from benchtop_sim.experts.base import FSMExpert, PlaybackExpert
from benchtop_sim.experts.errors import ExpertError, PlanError
from benchtop_sim.experts.frames import jaw_heading, tool_down_rotation, yaw_of
from benchtop_sim.experts.gripper import CLOSED, OPEN
from benchtop_sim.experts.observe import ObservedObject, read_agent, read_objects
from benchtop_sim.experts.pick_lift import PickLiftExpert
from benchtop_sim.experts.planner import CartesianPlanner, Trajectory
from benchtop_sim.experts.push import PushExpert
from benchtop_sim.experts.reach import ReachExpert
from benchtop_sim.kinematics import so101_chain

if TYPE_CHECKING:
    from benchtop_sim.env import BenchtopEnv
    from benchtop_sim.kinematics import KinematicChain

__all__ = [
    "CLOSED",
    "OPEN",
    "CartesianPlanner",
    "ExpertError",
    "FSMExpert",
    "ObservedObject",
    "PickLiftExpert",
    "PlanError",
    "PlaybackExpert",
    "PushExpert",
    "ReachExpert",
    "Trajectory",
    "jaw_heading",
    "make_expert",
    "read_agent",
    "read_objects",
    "tool_down_rotation",
    "yaw_of",
]


def make_expert(env: BenchtopEnv) -> FSMExpert:
    """Build the scripted expert for `env`'s task.

    Args:
        env: An environment whose `config.environment_state` is true, so object poses are in the
            observation. The arm chain is read from `env.model` (the mount pose is part of it).

    Returns:
        The expert. Call `reset(obs, info)` with every `env.reset` before `act`.

    Raises:
        ExpertError: If `environment_state` is off, or there is no expert for the task yet.

    Examples:
        >>> from benchtop_sim import BenchtopEnv, EnvConfig, PushTask
        >>> env = BenchtopEnv(PushTask(), EnvConfig(cameras=(), environment_state=True))
        >>> make_expert(env).object_names
        ('cube', 'goal')
        >>> env.close()
    """
    if not env.config.environment_state:
        raise ExpertError(
            "Scripted experts read object poses from the observation's environment_state, and this "
            f"environment (task {env.task!r}) was built without it. They do not read the simulator. "
            "Next: BenchtopEnv(task, EnvConfig(cameras=(), environment_state=True))."
        )
    names = tuple(obj.name for obj in env.task_def.scene_spec().objects if obj.placeable)
    chain = so101_chain(env.model)
    if env.task == "reach":
        return ReachExpert(chain, fps=env.config.fps, object_names=names)
    if env.task == "push":
        return _push(env, chain, names)
    if env.task == "pick_lift":
        return _pick_lift(env, chain, names)
    raise ExpertError(
        f"There is no scripted expert for task {env.task!r}. Experts exist for 'reach', 'push' and "
        "'pick_lift'; the others are added with their tasks. "
        "Next: make_expert(BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True)))."
    )


def _push(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> PushExpert:
    radius = getattr(env.task_def, "goal_radius_m", None)
    cube = next((obj for obj in env.task_def.scene_spec().objects if obj.name == "cube"), None)
    if not isinstance(radius, int | float) or isinstance(radius, bool) or cube is None:
        raise ExpertError(
            f"PushExpert needs a push task with `goal_radius_m` and a 'cube' object; got task {env.task!r}."
        )
    return PushExpert(
        chain,
        fps=env.config.fps,
        object_names=names,
        goal_radius_m=float(radius),
        cube_half_m=float(cube.size[0]),
    )


def _pick_lift(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> PickLiftExpert:
    min_lift = getattr(env.task_def, "min_lift_m", 0.05)
    lift = 0.07
    if isinstance(min_lift, int | float) and not isinstance(min_lift, bool) and math.isfinite(min_lift):
        lift = max(0.07, float(min_lift) + 0.02)
    return PickLiftExpert(chain, fps=env.config.fps, object_names=names, lift_m=lift)
