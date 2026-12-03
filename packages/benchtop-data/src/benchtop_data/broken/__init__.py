# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Broken datasets on purpose: plant known problems in a clean synthetic dataset (ADR-041).

Each `Problem` is one mistake people make when they record robot data (a joint recalibrated, frames dropped,
the gripper's units flipped, ...), planted so that the dataset doctor reports it and nothing else: exactly
its intended check finds it, with its intended severity, naming exactly the planted episodes (dataset-wide
problems name none). Tests pin that contract for every problem, so the fixtures double as the doctor's
regression suite, and lessons (P2's planted problems, P7's debugging clinic) reuse them.

```python
from benchtop_data import diagnose
from benchtop_data.broken import broken_dataset

broken = broken_dataset("idle-start", "gripper-chatter", seed=3)
report = diagnose(broken.dataset, config=broken.config)
print([(p.problem.check_id, p.episodes) for p in broken.planted])  # what was planted, and where
```

Everything is drawn from generators seeded from `seed`, so the same names and seed give the same dataset.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

import numpy as np

from benchtop_core.compat import FeatureSpec
from benchtop_data.broken.problems import (
    ALONE,
    FILM_SEED,
    LAG,
    PROBLEMS,
    RESHAPING,
    STAGES,
    WORKSPACE,
    Draft,
    Need,
    Planted,
    Problem,
)
from benchtop_data.checks.calibration import fingerprint
from benchtop_data.config import CoverageConfig, DoctorConfig
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE, DoctorDataset
from benchtop_data.stats import dataset_stats
from benchtop_data.synthetic import synthetic_dataset
from benchtop_data.synthetic_video import FRONT, attach_tracks, film_episode
from benchtop_data.vision import measure_frames

__all__ = [
    "PROBLEMS",
    "WORKSPACE",
    "BrokenDataset",
    "BrokenDatasetError",
    "Need",
    "Planted",
    "Problem",
    "broken_dataset",
]


class BrokenDatasetError(ValueError):
    """Problems that cannot be planted as asked.

    Attributes:
        kind: `unknown` (a name is not in `PROBLEMS`), `episodes` (too few episodes) or `combination`
            (the problems cannot be planted together).
        needed: The fewest episodes that would do, when `kind` is `episodes`.
    """

    def __init__(
        self, message: str, kind: Literal["unknown", "episodes", "combination"], needed: int = 0
    ) -> None:
        """Record the message, the kind of failure and the episodes needed."""
        super().__init__(message)
        self.kind = kind
        self.needed = needed


@dataclass(frozen=True, slots=True)
class BrokenDataset:
    """A synthetic dataset with known problems planted in it.

    Attributes:
        dataset: The dataset.
        planted: What was planted, in the order asked for.
        config: The doctor settings to check it with (the default thresholds; the cube's start area when
            the dataset has object positions).
        seed: The seed it was built from.
    """

    dataset: DoctorDataset
    planted: tuple[Planted, ...]
    config: DoctorConfig
    seed: int


# ---------------------------------------------------------------------------------------------- building


def broken_dataset(
    *names: str,
    n_episodes: int = 20,
    seed: int = 0,
    needs: Sequence[Need] = (),
) -> BrokenDataset:
    """Build a clean synthetic SO-101 dataset and plant problems in it.

    Each problem goes into its own episodes (drawn from the seed), so several problems never touch the same
    episode, and the doctor reports each with its own check. With no names, the dataset is clean: every check
    that runs passes.

    Args:
        *names: Problems to plant (keys of `PROBLEMS`), at most one per check.
        n_episodes: Episodes in the dataset (at least 10, and at least twice the episodes the problems use).
        seed: Seed of every random draw; the same names and seed give the same dataset.
        needs: Extra things the dataset should carry even without a problem that needs them, e.g. camera
            frames (`"video"`) for a clean counterpart of a vision problem.

    Returns:
        The dataset, what was planted, and the doctor settings to check it with.

    Raises:
        BrokenDatasetError: If a name is unknown or repeated, or there are too few episodes; or if the
            problems cannot be planted together: two for the same check, `renamed-joints` or `wrong-fps` with
            any other, a habit reported in every episode (`flipped-gripper`, `lagging-actions`,
            `recalibrated-arm`) with one that cuts or pads episodes (`abandoned-episode`, `idle-start`), or
            `mixed-strategies` with a camera problem.
    """
    problems = _validated(names, n_episodes)
    wanted: set[Need] = set(needs).union(*(p.needs for p in problems))
    pick = np.random.default_rng([seed, 35])
    dataset = synthetic_dataset(n_episodes, seed=seed, success_labels=True)
    if "video" in wanted:
        dataset = _swept(dataset)
    if "positions" in wanted:
        dataset = _with_positions(dataset, np.random.default_rng([seed, 37]))
    reference = fingerprint(dataset) if "reference" in wanted else None
    draft = Draft(dataset, np.random.default_rng([seed, 38]))
    pool = list(range(n_episodes))
    planted: list[Planted] = []
    chosen: dict[str, tuple[int, ...]] = {}
    for problem in problems:
        positions = tuple(sorted(int(k) for k in pick.choice(pool, size=problem.episodes, replace=False)))
        pool = [k for k in pool if k not in positions]
        chosen[problem.name] = positions
    for problem in problems:
        positions = chosen[problem.name]
        named = tuple(range(n_episodes)) if problem.names_every_episode else positions
        planted.append(Planted(problem, tuple(dataset.episodes[k].index for k in named)))
    for problem in sorted(problems, key=lambda p: STAGES.index(p.name)):
        if not problem.video:
            problem.plant(draft, chosen[problem.name])
    draft.dataset = _restat(draft.dataset, stale=draft.stale_stats)
    if "video" in wanted:
        draft.frames = [film_episode(draft.dataset, k, seed=FILM_SEED) for k in range(n_episodes)]
        for problem in problems:
            if problem.video:
                problem.plant(draft, chosen[problem.name])
        tracks = {k: {FRONT: measure_frames(frames)} for k, frames in enumerate(draft.frames)}
        draft.dataset = attach_tracks(draft.dataset, tracks)
    label = f"synthetic://so101-pick?seed={seed}" + (f"&broken={','.join(names)}" if names else "")
    final = replace(
        draft.dataset,
        source=label,
        path=label,
        declared_frames=sum(episode.length for episode in draft.dataset.episodes),
        calibration_reference=reference,
    )
    config = (
        DoctorConfig(coverage=CoverageConfig(area=WORKSPACE)) if "positions" in wanted else DoctorConfig()
    )
    return BrokenDataset(dataset=final, planted=tuple(planted), config=config, seed=seed)


def _validated(names: Sequence[str], n_episodes: int) -> list[Problem]:
    unknown = [name for name in names if name not in PROBLEMS]
    if unknown:
        raise BrokenDatasetError(
            f"unknown problem {unknown[0]!r}; choose from: {', '.join(PROBLEMS)}", "unknown"
        )
    if len(set(names)) != len(names):
        raise BrokenDatasetError("each problem can be planted once", "combination")
    problems = [PROBLEMS[name] for name in names]
    checks = [p.check_id for p in problems]
    clash = next((c for c in checks if checks.count(c) > 1), None)
    if clash is not None:
        both = [p.name for p in problems if p.check_id == clash]
        raise BrokenDatasetError(
            f"{' and '.join(both)} are both found by {clash}; plant one problem per check", "combination"
        )
    alone = next((name for name in names if name in ALONE), None)
    if alone is not None and len(names) > 1:
        raise BrokenDatasetError(f"{alone} {ALONE[alone]}; plant it on its own", "combination")
    habit = next((p.name for p in problems if p.names_every_episode), None)
    reshaping = next((name for name in names if name in RESHAPING), None)
    if habit is not None and reshaping is not None:
        raise BrokenDatasetError(
            f"{habit} is reported in every episode, but {reshaping} leaves some too short or too still to "
            "judge; plant them separately",
            "combination",
        )
    if "mixed-strategies" in names and any(p.video for p in problems):
        raise BrokenDatasetError(
            "mixed-strategies cannot be combined with camera problems: filmed datasets sweep the arm, which "
            "hides the two routes",
            "combination",
        )
    needed = max(10, 2 * sum(p.episodes for p in problems))
    if n_episodes < needed:
        raise BrokenDatasetError(
            f"{n_episodes} episodes are too few: use at least {needed}, so most episodes stay clean",
            "episodes",
            needed,
        )
    return problems


def _swept(dataset: DoctorDataset) -> DoctorDataset:
    """Sweep the shoulder 25° back and forth every 2 s, so the arm moves visibly in most frames (D13–D15).

    The plain pick moves about 0.3° a frame: filmed, consecutive pictures barely differ, which D15 cannot
    tell from a stalled camera. The state follows the command 2 frames later, as everywhere else.
    """
    episodes = []
    for episode in dataset.episodes:
        seconds = np.arange(episode.length) / dataset.fps
        sweep = 25.0 * np.sin(2 * np.pi * seconds / 2.0)
        values = dict(episode.values)
        action, state = values[ACTION].copy(), values[STATE].copy()
        action[:, 0] += sweep
        state[:, 0] += np.concatenate([np.zeros(LAG), sweep[:-LAG]])
        values[ACTION], values[STATE] = action, state
        episodes.append(replace(episode, values=MappingProxyType(values)))
    return replace(dataset, episodes=tuple(episodes))


def _with_positions(dataset: DoctorDataset, rng: np.random.Generator) -> DoctorDataset:
    """Add `observation.environment_state` with the cube's start position, spread evenly over `WORKSPACE`."""
    starts = np.column_stack(
        [rng.uniform(*WORKSPACE.x, len(dataset.episodes)), rng.uniform(*WORKSPACE.y, len(dataset.episodes))]
    )
    episodes = []
    for episode, (x, y) in zip(dataset.episodes, starts, strict=True):
        places = np.tile([x, y, 0.0125], (episode.length, 1))
        episodes.append(
            replace(episode, values=MappingProxyType({**episode.values, ENVIRONMENT_STATE: places}))
        )
    features = {
        **dataset.features,
        ENVIRONMENT_STATE: FeatureSpec(dtype="float32", shape=(3,), names=("cube.x", "cube.y", "cube.z")),
    }
    return replace(dataset, episodes=tuple(episodes), features=MappingProxyType(features))


def _restat(dataset: DoctorDataset, *, stale: bool) -> DoctorDataset:
    """Attach statistics of the data, or (stale) of only its first half, as if the rest came later (D16)."""
    names = tuple(name for name in (STATE, ACTION, ENVIRONMENT_STATE) if name in dataset.features)
    source = replace(dataset, episodes=dataset.episodes[: len(dataset.episodes) // 2]) if stale else dataset
    computed = dataset_stats(source, names)
    return replace(dataset, stats=MappingProxyType({k: MappingProxyType(v) for k, v in computed.items()}))
