# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Read the observation a scripted expert is allowed to see.

Experts use `agent_pos` (the six joint positions) and `environment_state` (one pose per placeable object,
in the order of the task's scene). Both are fields of the policy observation when the environment is
created with `EnvConfig(environment_state=True)`. An expert never reads `MjData`, a mocap id, or a task's
privileged attributes such as `ReachTask.target_joints`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.experts.errors import ExpertError
from benchtop_sim.experts.frames import yaw_of
from benchtop_sim.so101 import NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["POSE_SIZE", "ObservedObject", "read_agent", "read_objects"]

FloatArray = npt.NDArray[np.float64]
POSE_SIZE: Final[int] = 7
"""Numbers per object in `environment_state`: xyz metres, then a `(w, x, y, z)` quaternion."""


@dataclass(frozen=True, slots=True)
class ObservedObject:
    """One object's pose as `environment_state` reports it.

    Attributes:
        name: Object name, matching the task scene.
        position: Centre in the world frame, metres, shape `(3,)`.
        quaternion: Orientation `(w, x, y, z)`, shape `(4,)`.
    """

    name: str
    position: FloatArray
    quaternion: FloatArray

    @property
    def yaw(self) -> float:
        """Rotation about the world `z` axis, radians."""
        return yaw_of(self.quaternion)


def read_agent(obs: Mapping[str, object]) -> FloatArray:
    """Return the six joint positions in `obs["agent_pos"]` as `float64`.

    Args:
        obs: An observation from `BenchtopEnv.reset` or `step`.

    Returns:
        A copy, shape `(6,)`, LeRobot units. Mutating it does not change `obs`.

    Raises:
        ExpertError: If `agent_pos` is missing or is not six finite numbers.

    Examples:
        >>> read_agent({"agent_pos": [0, -60, 60, 35, 0, 30]}).shape
        (6,)
    """
    if "agent_pos" not in obs:
        raise ExpertError(
            "The observation has no `agent_pos` (the six joint positions, in LeRobot units). "
            "Pass the dict returned by env.reset or env.step."
        )
    agent = np.asarray(obs["agent_pos"], dtype=np.float64)
    if agent.shape != (NUM_JOINTS,) or not np.all(np.isfinite(agent)):
        raise ExpertError(
            f"`agent_pos` must be {NUM_JOINTS} finite joint values (degrees for the arm, gripper 0 to 100); "
            f"got shape {agent.shape}."
        )
    return agent.copy()


def read_objects(obs: Mapping[str, object], names: Sequence[str]) -> dict[str, ObservedObject]:
    """Decode `environment_state` into one pose per name, in the given order.

    Args:
        obs: An observation from an environment built with `EnvConfig(environment_state=True)`.
        names: Placeable object names in scene order (the order the environment concatenates their poses).

    Returns:
        A mapping of those names to poses. The poses are copies.

    Raises:
        ExpertError: If `environment_state` is missing, or its length does not match `names`.

    Examples:
        >>> poses = read_objects({"environment_state": [0.2, 0.0, 0.015, 1, 0, 0, 0]}, ("cube",))
        >>> poses["cube"].position.round(3).tolist()
        [0.2, 0.0, 0.015]
    """
    if "environment_state" not in obs:
        raise ExpertError(
            "The observation has no `environment_state`, so the expert cannot see where the objects are. "
            "Scripted experts read object poses from that array, which is present when the environment is "
            "created with EnvConfig(environment_state=True). They do not read the simulator. "
            "Next: BenchtopEnv(task, EnvConfig(cameras=(), environment_state=True))."
        )
    state = np.asarray(obs["environment_state"], dtype=np.float64)
    expected = POSE_SIZE * len(names)
    listed = ", ".join(names) if names else "no objects"
    if state.shape != (expected,) or not np.all(np.isfinite(state)):
        raise ExpertError(
            f"`environment_state` should be {expected} finite numbers (xyz and a quaternion for {listed}, "
            f"in that order); got shape {state.shape}."
        )
    objects: dict[str, ObservedObject] = {}
    for index, name in enumerate(names):
        if name in objects:
            raise ExpertError(
                f"Object name {name!r} is repeated in the expert's object list {tuple(names)}. "
                "Names follow the placeable objects of the task scene, which are unique."
            )
        block = state[index * POSE_SIZE : (index + 1) * POSE_SIZE]
        objects[name] = ObservedObject(name, block[:3].copy(), block[3:].copy())
    return objects
