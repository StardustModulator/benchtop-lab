# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Record a case's clean demonstrations in memory, with the scripted `pick_place` expert (state only).

The episodes become a `benchtop_data.DoctorDataset`, so the faults are planted with the same tools as the
dataset doctor's broken fixtures (ADR-041) and written with LeRobot's own writer. Only successful episodes are
kept; a seed whose episode fails is skipped, as `benchtop demo` does.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from types import MappingProxyType
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from benchtop_core.compat import FeatureSpec
from benchtop_core.errors import BenchtopError
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE, DoctorDataset, EpisodeData
from benchtop_data.synthetic import SUCCESS
from benchtop_sim import JOINT_NAMES, BenchtopEnv, EnvConfig, so101_chain
from benchtop_sim.demo import object_names, record_episode
from benchtop_sim.experts import CarryPlan, PickPlaceExpert
from benchtop_sim.kinematics import arm_radians
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks import make_task

__all__ = [
    "FPS",
    "TASK",
    "TRACKER",
    "Recording",
    "Tracker",
    "instruction",
    "place_names",
    "record",
    "rest_tracker",
    "to_dataset",
]

TASK: Final = "pick_place"
"""The clinic's task (PLAN §6.2 lists P7 among `pick_place`'s projects)."""
FPS: Final = 30
TRACKER: Final = ("tracker.x", "tracker.y", "tracker.z")
"""Names of the three tracker readings the `leader-in-view` case adds to `environment_state` (metres)."""
_POSE: Final = ("x", "y", "z", "qw", "qx", "qy", "qz")

type FloatArray = npt.NDArray[np.float64]
type Tracker = Literal["none", "leader", "rest"]


class _OtherFaces(PickPlaceExpert):
    """The `pick_place` expert, grasping the cube by its other pair of faces (the wrist turns 90° more)."""

    def plan_carry(self, obs: Mapping[str, object], info: Mapping[str, object]) -> CarryPlan:
        """The usual plan, with both jaw headings turned a quarter turn."""
        plan = super().plan_carry(obs, info)
        return replace(
            plan,
            grasp_heading=plan.grasp_heading + math.pi / 2,
            place_heading=plan.place_heading + math.pi / 2,
        )


@dataclass(frozen=True, slots=True)
class Recording:
    """Clean demonstrations, as recorded.

    Attributes:
        seeds: Each kept episode's environment seed.
        states: Each episode's `observation.state`, shape `(frames, 6)`.
        actions: Each episode's `action`, shape `(frames, 6)`.
        places: Each episode's `observation.environment_state` (cube and box poses), shape `(frames, 14)`.
        tracker: Each episode's tracker readings: where the leader arm commanded the gripper (`TRACKER`,
            metres), shape `(frames, 3)`.
        place_names: Names of the `places` columns.
        instruction: The task's language instruction.
        tried: Seeds tried, kept or not.
    """

    seeds: tuple[int, ...]
    states: tuple[FloatArray, ...]
    actions: tuple[FloatArray, ...]
    places: tuple[FloatArray, ...]
    tracker: tuple[FloatArray, ...]
    place_names: tuple[str, ...]
    instruction: str
    tried: int


def record(
    episodes: int,
    first_seed: int,
    *,
    other_faces: Callable[[int], bool] = lambda _: False,
) -> Recording:
    """Record successful `pick_place` episodes with the scripted expert, from consecutive `train` seeds.

    Args:
        episodes: How many successful episodes to keep.
        first_seed: The first seed to try; seeds that fail are skipped.
        other_faces: Given an episode's seed, whether to grasp by the other pair of faces (the second strategy
            of `mixed-strategies`). Deciding by seed keeps a case and its clean variant on the same seeds
            unless one strategy fails on a seed the other succeeds on.

    Returns:
        The recording.

    Raises:
        BenchtopError: If the expert fails too often to reach `episodes` within `2 * episodes + 10` seeds.
    """
    env = BenchtopEnv(make_task(TASK), EnvConfig(cameras=(), environment_state=True))
    instruction = env.task_description  # one wording for every frame: state-based policies ignore it
    try:
        chain = so101_chain(env.model)
        names = object_names(env)
        experts = {
            turned: (_OtherFaces if turned else PickPlaceExpert)(
                chain, fps=env.config.fps, object_names=names
            )
            for turned in (False, True)
        }
        kept: list[tuple[int, list[dict[str, Any]]]] = []
        cap = 2 * episodes + 10
        tried = 0
        while len(kept) < episodes and tried < cap:
            frames: list[dict[str, Any]] = []
            seed = first_seed + tried
            summary = record_episode(env, experts[other_faces(seed)], seed, frames.append)
            tried += 1
            if summary.success:
                kept.append((seed, frames))
    finally:
        env.close()
    if len(kept) < episodes:
        raise BenchtopError(
            f"The scripted expert succeeded in only {len(kept)} of {tried} pick_place episodes.",
            cause="the simulator or the expert changed, so the case cannot be generated as designed.",
            fix="run `benchtop envs expert-report pick_place --episodes 20` to see why the expert fails.",
        )
    states = tuple(np.array([f["observation.state"] for f in fr], np.float64) for _, fr in kept)
    actions = tuple(np.array([f["action"] for f in fr], np.float64) for _, fr in kept)
    places = tuple(np.array([f["observation.environment_state"] for f in fr], np.float64) for _, fr in kept)
    tracker = tuple(chain.fk_batch(arm_radians(action))[0] for action in actions)
    return Recording(
        seeds=tuple(seed for seed, _ in kept),
        states=states,
        actions=actions,
        places=places,
        tracker=tracker,
        place_names=tuple(f"{name}.{part}" for name in names for part in _POSE),
        instruction=instruction,
        tried=tried,
    )


def place_names() -> tuple[str, ...]:
    """The names of `pick_place`'s `environment_state`: the cube's and the box's pose."""
    return tuple(f"{name}.{part}" for name in ("cube", "box") for part in _POSE)


@cache
def instruction() -> str:
    """The wording of the instruction every clinic dataset stores (the `language` stream of seed 0)."""
    env = BenchtopEnv(make_task(TASK), EnvConfig(cameras=()))
    try:
        return env.task_description
    finally:
        env.close()


@cache
def rest_tracker() -> tuple[float, float, float]:
    """What the tracker reads with the leader arm parked at the SO-101's home pose (metres, world frame)."""
    env = BenchtopEnv(make_task(TASK), EnvConfig(cameras=()))
    try:
        position = so101_chain(env.model).fk_batch(arm_radians(np.asarray(HOME, np.float64))[None, :])[0][0]
    finally:
        env.close()
    return (float(position[0]), float(position[1]), float(position[2]))


def to_dataset(recording: Recording, label: str, *, tracker: Tracker = "none") -> DoctorDataset:
    """The recording as a doctor dataset: state, action, environment state and success labels at 30 fps.

    Args:
        recording: The clean demonstrations.
        label: The dataset's source label.
        tracker: Whether `environment_state` ends with the three tracker readings (`TRACKER`), and what they
            read: `leader` follows the leader arm as recorded, `rest` holds the leader's rest position (the
            leader out of reach of the tracker), `none` leaves them out.

    Returns:
        The dataset; its statistics are left unset (the writer computes them).
    """
    joint = FeatureSpec(dtype="float32", shape=(len(JOINT_NAMES),), names=tuple(JOINT_NAMES))
    columns = recording.place_names + (TRACKER if tracker != "none" else ())
    counter = FeatureSpec(dtype="int64", shape=(1,), names=None)
    features = {
        STATE: joint,
        ENVIRONMENT_STATE: FeatureSpec(dtype="float32", shape=(len(columns),), names=columns),
        ACTION: joint,
        SUCCESS: FeatureSpec(dtype="bool", shape=(1,), names=None),
        "timestamp": FeatureSpec(dtype="float32", shape=(1,), names=None),
        "frame_index": counter,
        "episode_index": counter,
        "index": counter,
        "task_index": counter,
    }
    episodes = []
    rest = np.asarray(rest_tracker(), np.float64)
    for index, (state, action, places, follow) in enumerate(
        zip(recording.states, recording.actions, recording.places, recording.tracker, strict=True)
    ):
        frames = len(state)
        success = np.zeros((frames, 1))
        success[-1] = 1.0
        env_state = places
        if tracker == "leader":
            env_state = np.hstack([places, follow])
        elif tracker == "rest":
            env_state = np.hstack([places, np.tile(rest, (frames, 1))])
        episodes.append(
            EpisodeData(
                index=index,
                declared_length=frames,
                timestamp=np.arange(frames, dtype=np.float64) / FPS,
                frame_index=np.arange(frames, dtype=np.int64),
                values=MappingProxyType(
                    {STATE: state, ENVIRONMENT_STATE: env_state, ACTION: action, SUCCESS: success}
                ),
            )
        )
    return DoctorDataset(
        source=label,
        repo_id=None,
        path=label,
        codebase_version="v3.0",
        fps=float(FPS),
        robot_type="so_follower",
        features=MappingProxyType(features),
        declared_episodes=len(episodes),
        declared_frames=sum(e.length for e in episodes),
        episodes=tuple(episodes),
    )
