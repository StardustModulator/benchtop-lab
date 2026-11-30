# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean synthetic SO-101 datasets for tests and teaching: start from one, break one thing, run the doctor.

Each episode is a pick motion in LeRobot units: from a home pose the arm reaches a random target with a
minimum-jerk profile, the gripper closes on an object (the measured opening stalls above the command, as a
real gripper does), and the arm lifts. The state follows the action two frames later, with a little sensor
noise.
Everything is drawn from a `numpy.random.Generator` seeded explicitly, so the same seed gives the same data.
"""

from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from benchtop_core.compat import FeatureSpec
from benchtop_data.dataset import ACTION, STATE, DoctorDataset, EpisodeData
from benchtop_data.so101 import JOINT_NAMES

__all__ = ["HOME", "replace_episode", "synthetic_dataset", "synthetic_episode"]

type FloatArray = npt.NDArray[np.float64]

HOME: Final[tuple[float, ...]] = (0.0, -60.0, 60.0, 35.0, 0.0, 60.0)
"""Folded start pose with the gripper open, in LeRobot units (degrees; gripper percent)."""

_LAG: Final = 2
_NOISE: Final = 0.05
_GRASPED: Final = 25.0
_REACH_SPAN: Final = np.array([40.0, 30.0, 30.0, 25.0, 40.0])


def _min_jerk(start: FloatArray, stop: FloatArray, frames: int) -> FloatArray:
    tau = np.linspace(0.0, 1.0, frames)[:, None]
    shape = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return np.asarray(start + (stop - start) * shape, np.float64)


def synthetic_episode(index: int, rng: np.random.Generator, *, fps: float = 30.0) -> EpisodeData:
    """Draw one clean pick episode of 3 to 5 seconds.

    Args:
        index: Episode index to record.
        rng: Source of randomness (target pose and timing).
        fps: Frame rate.

    Returns:
        The episode, with timestamps from 0 at `1/fps` steps.
    """
    home = np.asarray(HOME)
    target = home.copy()
    target[:5] += rng.uniform(-1.0, 1.0, 5) * _REACH_SPAN
    lifted = target.copy()
    lifted[1] -= 15.0
    reach = int(rng.integers(round(1.5 * fps), round(2.5 * fps)))
    close = round(0.6 * fps)
    lift = int(rng.integers(round(0.9 * fps), round(1.5 * fps)))
    closed = target.copy()
    closed[5] = 0.0
    lifted[5] = 0.0
    action = np.concatenate(
        [_min_jerk(home, target, reach), _min_jerk(target, closed, close), _min_jerk(closed, lifted, lift)]
    )
    state = np.concatenate([np.repeat(action[:1], _LAG, axis=0), action[:-_LAG]])
    state[:, 5] = np.maximum(state[:, 5], _GRASPED)  # the object stops the fingers
    state = state + rng.normal(0.0, _NOISE, state.shape)
    frames = len(action)
    return EpisodeData(
        index=index,
        declared_length=frames,
        timestamp=np.arange(frames, dtype=np.float32).astype(np.float64) / fps,
        frame_index=np.arange(frames, dtype=np.int64),
        values=MappingProxyType({STATE: state, ACTION: action}),
    )


def synthetic_dataset(n_episodes: int = 20, *, seed: int = 0, fps: float = 30.0) -> DoctorDataset:
    """Build a clean SO-101 dataset that passes every check.

    Args:
        n_episodes: Number of episodes.
        seed: Seed of the generator; the same seed gives the same dataset.
        fps: Frame rate.

    Returns:
        The dataset, labelled `synthetic://so101-pick?seed=<seed>`.
    """
    rng = np.random.default_rng(seed)
    episodes = tuple(synthetic_episode(index, rng, fps=fps) for index in range(n_episodes))
    joint = FeatureSpec(dtype="float32", shape=(len(JOINT_NAMES),), names=JOINT_NAMES)
    scalar = FeatureSpec(dtype="float32", shape=(1,), names=None)
    counter = FeatureSpec(dtype="int64", shape=(1,), names=None)
    features = {
        STATE: joint,
        ACTION: joint,
        "timestamp": scalar,
        "frame_index": counter,
        "episode_index": counter,
        "index": counter,
        "task_index": counter,
    }
    source = f"synthetic://so101-pick?seed={seed}"
    return DoctorDataset(
        source=source,
        repo_id=None,
        path=source,
        codebase_version="v3.0",
        fps=fps,
        robot_type="so_follower",
        features=MappingProxyType(features),
        declared_episodes=n_episodes,
        declared_frames=sum(episode.length for episode in episodes),
        episodes=episodes,
    )


def replace_episode(dataset: DoctorDataset, index: int, **values: npt.NDArray[Any]) -> DoctorDataset:
    """Return a copy of a dataset with some of one episode's feature arrays replaced.

    Args:
        dataset: The dataset.
        index: Position of the episode in `dataset.episodes`.
        **values: Feature name → new `(frames, components)` array (`timestamp` and `frame_index` are 1-D).

    Returns:
        The new dataset; the original is unchanged.
    """
    episode = dataset.episodes[index]
    columns = dict(episode.values)
    changes: dict[str, object] = {}
    for name, array in values.items():
        if name in {"timestamp", "frame_index"}:
            changes[name] = array
        else:
            columns[name] = np.asarray(array, np.float64)
    changed = replace(episode, values=MappingProxyType(columns), **changes)  # type: ignore[arg-type]
    episodes = (*dataset.episodes[:index], changed, *dataset.episodes[index + 1 :])
    return replace(dataset, episodes=episodes)
