# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean synthetic SO-101 datasets for tests and teaching: start from one, break one thing, run the doctor.

Each episode is a pick motion in LeRobot units: from near a home pose (each arm joint within ±3°, like the
simulator's default start noise) the arm reaches a random target with a minimum-jerk profile, the gripper
closes on an object (the measured opening stalls above the command, as a real gripper does), and the arm
lifts. The state follows the action two frames later, with a little sensor noise.
With `success_labels=True` the dataset also has LeRobot's per-frame `next.success` column, true on the last
frame (Benchtop episodes end on the first successful step).
Everything is drawn from a `numpy.random.Generator` seeded explicitly, so the same seed gives the same data.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from benchtop_core.compat import FeatureSpec
from benchtop_data.dataset import ACTION, STATE, DoctorDataset, EpisodeData
from benchtop_data.so101 import JOINT_NAMES
from benchtop_data.stats import dataset_stats

__all__ = ["HOME", "SUCCESS", "replace_episode", "synthetic_dataset", "synthetic_episode"]

type FloatArray = npt.NDArray[np.float64]

HOME: Final[tuple[float, ...]] = (0.0, -60.0, 60.0, 35.0, 0.0, 60.0)
"""Folded start pose with the gripper open, in LeRobot units (degrees; gripper percent)."""

_LAG: Final = 2
_NOISE: Final = 0.05
_GRASPED: Final = 25.0
_REACH_SPAN: Final = np.array([40.0, 30.0, 30.0, 25.0, 40.0])
_START_NOISE: Final = 3.0
SUCCESS: Final = "next.success"
"""LeRobot's per-frame success column."""


def _min_jerk(start: FloatArray, stop: FloatArray, frames: int) -> FloatArray:
    tau = np.linspace(0.0, 1.0, frames)[:, None]
    shape = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return np.asarray(start + (stop - start) * shape, np.float64)


def synthetic_episode(
    index: int,
    rng: np.random.Generator,
    *,
    fps: float = 30.0,
    start_pose: Sequence[float] | None = None,
    success_labels: bool = False,
    detour_deg: float = 0.0,
) -> EpisodeData:
    """Draw one clean pick episode of 3 to 5 seconds.

    Args:
        index: Episode index to record.
        rng: Source of randomness (target pose, timing and sensor noise).
        fps: Frame rate.
        start_pose: The pose the episode starts from (default `HOME`); the targets are drawn around `HOME`.
        success_labels: Add a `next.success` column, true on the last frame.
        detour_deg: Swing `shoulder_pan` out by this many degrees halfway through the reach (and back), as if
            going round something: a different strategy (D10). Draws nothing extra from `rng`. Large swings
            on top of a wide target can leave the SO-101's joint range, which D5 then reports.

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
    noise = rng.normal(0.0, _NOISE, (reach + close + lift, len(HOME)))
    start = home if start_pose is None else np.asarray(start_pose, np.float64)
    closed = target.copy()
    closed[5] = 0.0
    lifted[5] = 0.0
    action = np.concatenate(
        [_min_jerk(start, target, reach), _min_jerk(target, closed, close), _min_jerk(closed, lifted, lift)]
    )
    action[:reach, 0] += detour_deg * np.sin(np.linspace(0.0, np.pi, reach)) ** 2
    state = np.concatenate([np.repeat(action[:1], _LAG, axis=0), action[:-_LAG]])
    state[:, 5] = np.maximum(state[:, 5], _GRASPED)  # the object stops the fingers
    state = state + noise
    frames = len(action)
    return EpisodeData(
        index=index,
        declared_length=frames,
        timestamp=np.arange(frames, dtype=np.float32).astype(np.float64) / fps,
        frame_index=np.arange(frames, dtype=np.int64),
        values=MappingProxyType({STATE: state, ACTION: action, **_success(frames, success_labels)}),
    )


def _success(frames: int, labelled: bool) -> dict[str, FloatArray]:
    if not labelled:
        return {}
    column = np.zeros((frames, 1))
    column[-1] = 1.0
    return {SUCCESS: column}


def synthetic_dataset(
    n_episodes: int = 20,
    *,
    seed: int = 0,
    fps: float = 30.0,
    success_labels: bool = False,
    stats: bool = False,
    detours: Mapping[int, float] | None = None,
) -> DoctorDataset:
    """Build a clean SO-101 dataset that passes every check.

    Args:
        n_episodes: Number of episodes.
        seed: Seed of the generator; the same seed gives the same dataset.
        fps: Frame rate.
        success_labels: Add LeRobot's `next.success` column (every episode succeeds on its last frame), so
            D9 runs instead of being skipped.
        stats: Attach statistics computed from the data, as LeRobot stores them in `meta/stats.json`, so
            D16 runs instead of being skipped.
        detours: Episode index → degrees by which that episode's reach swings out sideways (see
            `synthetic_episode`); for a dataset that mixes strategies (D10).

    Returns:
        The dataset, labelled `synthetic://so101-pick?seed=<seed>`.
    """
    rng = np.random.default_rng(seed)
    # start poses come from their own stream, so every other random draw is the same as before they existed
    starts = np.asarray(HOME) + np.pad(
        np.random.default_rng([seed, 1]).uniform(-_START_NOISE, _START_NOISE, (n_episodes, 5)),
        ((0, 0), (0, 1)),
    )
    episodes = tuple(
        synthetic_episode(
            index,
            rng,
            fps=fps,
            start_pose=starts[index],
            success_labels=success_labels,
            detour_deg=(detours or {}).get(index, 0.0),
        )
        for index in range(n_episodes)
    )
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
    if success_labels:
        features[SUCCESS] = FeatureSpec(dtype="bool", shape=(1,), names=None)
    source = f"synthetic://so101-pick?seed={seed}"
    dataset = DoctorDataset(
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
    if not stats:
        return dataset
    computed = dataset_stats(dataset, (STATE, ACTION))
    return replace(dataset, stats=MappingProxyType({k: MappingProxyType(v) for k, v in computed.items()}))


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
