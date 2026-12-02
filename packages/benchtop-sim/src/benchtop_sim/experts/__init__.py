# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted experts for the SO-101 tasks.

An expert is a finite-state machine. It plans Cartesian waypoints for the gripper and tracks them with
inverse kinematics, opening and closing the gripper along the way. It reads only what a state-based policy
reads: `agent_pos` and `environment_state` (object poses, ADR-005). It does not read the simulator. The
oracles in `benchtop_sim.oracles` do read the simulator; they prove a task can be solved, and they are not
these experts. The `sort` expert also reads the episode's instruction, the text a language-conditioned
policy receives, because nothing else says which cube to move (ADR-033).

`make_expert` builds the expert for an environment (any task in `EXPERT_TASKS`). The environment must be
created with `EnvConfig(environment_state=True)`.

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
from typing import TYPE_CHECKING, Final

from benchtop_sim.experts.base import FSMExpert, PlaybackExpert
from benchtop_sim.experts.carry import CarryExpert, CarryPlan, CarryTiming, onto
from benchtop_sim.experts.errors import ExpertError, PlanError
from benchtop_sim.experts.frames import (
    NEAR_OBSTACLE_M,
    clear_heading,
    jaw_heading,
    tool_down_rotation,
    yaw_of,
)
from benchtop_sim.experts.gripper import CLOSED, OPEN
from benchtop_sim.experts.observe import ObservedObject, read_agent, read_objects
from benchtop_sim.experts.obstacle import DetourTiming, ObstaclePlaceExpert, draw_route
from benchtop_sim.experts.pick_lift import PickLiftExpert
from benchtop_sim.experts.place import PickPlaceExpert, SortExpert, named_colour
from benchtop_sim.experts.planner import CartesianPlanner, Trajectory
from benchtop_sim.experts.push import PushExpert
from benchtop_sim.experts.reach import ReachExpert
from benchtop_sim.experts.stack import StackExpert
from benchtop_sim.kinematics import so101_chain

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from benchtop_sim.env import BenchtopEnv
    from benchtop_sim.kinematics import KinematicChain

__all__ = [
    "CLOSED",
    "EXPERT_TASKS",
    "NEAR_OBSTACLE_M",
    "OPEN",
    "CarryExpert",
    "CarryPlan",
    "CarryTiming",
    "CartesianPlanner",
    "DetourTiming",
    "ExpertError",
    "FSMExpert",
    "ObservedObject",
    "ObstaclePlaceExpert",
    "PickLiftExpert",
    "PickPlaceExpert",
    "PlanError",
    "PlaybackExpert",
    "PushExpert",
    "ReachExpert",
    "SortExpert",
    "StackExpert",
    "Trajectory",
    "clear_heading",
    "draw_route",
    "jaw_heading",
    "make_expert",
    "named_colour",
    "onto",
    "read_agent",
    "read_objects",
    "tool_down_rotation",
    "yaw_of",
]


EXPERT_TASKS: Final[tuple[str, ...]] = (
    "reach",
    "push",
    "pick_lift",
    "pick_place",
    "sort",
    "stack",
    "obstacle_place",
)
"""The tasks `make_expert` has a scripted expert for."""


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
    build = _BUILDERS.get(env.task)
    if build is None:
        raise ExpertError(
            f"There is no scripted expert for task {env.task!r}. Experts exist for "
            f"{', '.join(repr(task) for task in EXPERT_TASKS)}; the others are added with their tasks. "
            "Next: make_expert(BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True)))."
        )
    return build(env, so101_chain(env.model), names)


def _reach(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> ReachExpert:
    return ReachExpert(chain, fps=env.config.fps, object_names=names)


def _pick_place(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> PickPlaceExpert:
    return PickPlaceExpert(chain, fps=env.config.fps, object_names=names)


def _sort(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> SortExpert:
    return SortExpert(chain, fps=env.config.fps, object_names=names, instruction=lambda: env.task_description)


def _stack(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> StackExpert:
    return StackExpert(chain, fps=env.config.fps, object_names=names)


def _obstacle_place(env: BenchtopEnv, chain: KinematicChain, names: tuple[str, ...]) -> ObstaclePlaceExpert:
    # The route is drawn from the episode seed, so it does not depend on the order episodes run in.
    return ObstaclePlaceExpert(
        chain, fps=env.config.fps, object_names=names, episode_seed=lambda: env.episode_seed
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


_BUILDERS: Final[Mapping[str, Callable[[BenchtopEnv, KinematicChain, tuple[str, ...]], FSMExpert]]] = {
    "reach": _reach,
    "push": _push,
    "pick_lift": _pick_lift,
    "pick_place": _pick_place,
    "sort": _sort,
    "stack": _stack,
    "obstacle_place": _obstacle_place,
}
if tuple(_BUILDERS) != EXPERT_TASKS:  # pragma: no cover - a guard for whoever adds the next expert
    raise RuntimeError("benchtop_sim.experts: EXPERT_TASKS and the expert builders disagree.")
