# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D10 · Strategy consistency: demonstrations that solve the task in two or more different ways.

When some demonstrations go round an obstacle on the left and others on the right, or some grasp from above
and others from the side, a policy that can only represent one way of acting tends to average them, and the
average of two good paths is often a bad one (straight into the obstacle). The doctor compares every pair of
episodes' arm-joint trajectories with dynamic time warping (`benchtop_data.trajectories`), after removing
from each the straight line from its first to its last pose, so that where episodes start and end (D12, D11)
does not count, only the shape of the path between. It then looks for groups separated by a gap much wider
than the distance between neighbouring episodes. A continuum of variations, such as objects placed anywhere in
a region, has no such gap and is left alone.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._components import Layout, component_span, layout
from benchtop_data.checks._text import delete_command, episode_list, number, plural
from benchtop_data.config import DoctorConfig, StrategyConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.trajectories import (
    DistanceGroups,
    dtw_distances,
    groups_at,
    minimum_spanning_tree,
    nearest_neighbour_distances,
    path_shape,
    resample,
)

__all__ = ["StrategyCheck", "StrategyGroups", "strategy_groups"]

type FloatArray = npt.NDArray[np.float64]

_SAME: Final = 1e-9
_ORDINALS: Final = ("first", "second", "third", "fourth", "fifth")


@dataclass(frozen=True, slots=True)
class StrategyGroups:
    """The result of comparing a dataset's episodes (see `strategy_groups`).

    Attributes:
        feature: The feature the trajectories came from.
        episodes: Episode index of each compared trajectory, in dataset order.
        trajectories: `(episodes, points, arm joints)` path shapes (resampled, minus the straight line from
            first to last pose), in the units compared (degrees for the SO-101; otherwise
            fractions of the arm joints' median range).
        distances: DTW distance between every pair of episodes.
        scale: The typical distance from an episode to its nearest different neighbour (the median).
        groups: The episodes split at the separation threshold.
        strategies: Group numbers large enough to count as strategies, largest first.
        names: Name of each arm joint compared.
        so101: Whether the units are degrees.
    """

    feature: str
    episodes: tuple[int, ...]
    trajectories: FloatArray
    distances: FloatArray
    scale: float
    groups: DistanceGroups
    strategies: tuple[int, ...]
    names: tuple[str, ...]
    so101: bool

    def members(self, strategy: int) -> list[int]:
        """Episode indices of a strategy group (by its position in `strategies`)."""
        return [self.episodes[i] for i in self.groups.members(self.strategies[strategy])]

    def medoid(self, strategy: int) -> int:
        """Position (in `episodes`) of the episode closest to all others of its group: the typical one."""
        rows = self.groups.members(self.strategies[strategy])
        within = self.distances[np.ix_(rows, rows)].sum(axis=1)
        return rows[int(np.argmin(within))]

    def gap(self) -> float:
        """The shortest DTW distance between episodes of different strategy groups."""
        best = math.inf
        for a in range(len(self.strategies)):
            for b in range(a + 1, len(self.strategies)):
                rows = self.groups.members(self.strategies[a])
                cols = self.groups.members(self.strategies[b])
                best = min(best, float(self.distances[np.ix_(rows, cols)].min()))
        return best


def strategy_groups(dataset: DoctorDataset, settings: StrategyConfig) -> StrategyGroups | None:
    """Compare the arm trajectories of a dataset's episodes and group them into strategies.

    Args:
        dataset: The dataset.
        settings: D10's thresholds.

    Returns:
        The comparison, or `None` when the dataset has too few usable episodes or no arm joints.
    """
    feature = _feature(dataset)
    components = None if feature is None else layout(dataset, feature)
    if feature is None or components is None or not components.arm:
        return None
    columns = list(components.arm)
    scale_by = _units(dataset, feature, components)
    if scale_by is not None and scale_by <= 0:
        return None  # the arm never moves (D4)
    picked: list[int] = []
    paths: list[FloatArray] = []
    for episode in dataset.episodes:
        values = episode.get(feature)
        if values is None:
            continue
        arm = values[:, columns]
        arm = arm[np.isfinite(arm).all(axis=1)]
        if len(arm) < settings.min_frames:
            continue
        if scale_by is not None:
            arm = arm / scale_by
        picked.append(episode.index)
        paths.append(path_shape(resample(arm, settings.points)))
    if len(picked) > settings.max_episodes:
        spread = np.unique(np.linspace(0, len(picked) - 1, settings.max_episodes).round().astype(np.int64))
        picked = [picked[i] for i in spread]
        paths = [paths[i] for i in spread]
    if len(picked) < settings.min_episodes:
        return None
    trajectories = np.stack(paths)
    distances = dtw_distances(trajectories, band=round(settings.band * (settings.points - 1)))
    scale = _spacing(distances)
    floor = settings.min_gap_deg if scale_by is None else settings.relative_min_gap
    groups = groups_at(
        minimum_spanning_tree(distances), len(picked), threshold=max(settings.separation * scale, floor)
    )
    needed = max(settings.min_group, math.ceil(settings.min_group_fraction * len(picked)))
    strategies = tuple(number for number, size in enumerate(groups.sizes) if size >= needed)
    return StrategyGroups(
        feature=feature,
        episodes=tuple(picked),
        trajectories=trajectories,
        distances=distances,
        scale=scale,
        groups=groups,
        strategies=strategies,
        names=tuple(components.names[c] for c in columns),
        so101=scale_by is None,
    )


def _spacing(distances: FloatArray) -> float:
    """The typical distance from an episode to its nearest *different* neighbour (the median).

    Exact duplicates (distance 0) are ignored, so a dataset where every episode was saved twice is judged like
    the same dataset saved once; only when every episode is identical is the spacing 0.
    """
    apart = np.where(distances > _SAME, distances, np.inf)
    nearest = nearest_neighbour_distances(apart)
    nearest = nearest[np.isfinite(nearest)]
    return float(np.median(nearest)) if len(nearest) else 0.0


def _feature(dataset: DoctorDataset) -> str | None:
    """The commanded action if it is usable (what a policy learns to output), otherwise the state."""
    for name in (ACTION, STATE):
        if dataset.has(name) and layout(dataset, name) is not None:
            return name
    return None


def _units(dataset: DoctorDataset, feature: str, components: Layout) -> float | None:
    """`None` for SO-101 degrees; otherwise the arm joints' median range, to compare in fractions of it.

    One scale for every joint keeps the geometry: a joint that swings far is not shrunk by its own swing.
    """
    if components.so101:
        return None
    spans = component_span(dataset, feature, components.arm)
    moving = spans[spans > 0]
    return float(np.median(moving)) if len(moving) else 0.0


class StrategyCheck(Check):
    """D10: the demonstrations solve the task one way, not several."""

    id = "D10"
    title = "Strategy consistency"
    catches = "Groups of episodes that solve the task in clearly different ways (mixed strategies)"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        settings = config.strategy
        feature = _feature(dataset)
        if feature is None:
            return f"the dataset has neither a usable {ACTION} nor {STATE} (see D1)"
        components = layout(dataset, feature)
        if components is None:  # pragma: no cover - _feature only returns features with a layout
            return f"{feature} is not a flat vector (see D1)"
        if not components.arm:
            return f"{feature} has no arm joints"
        usable = sum(
            1
            for episode in dataset.episodes
            if (values := episode.get(feature)) is not None
            and int(np.isfinite(values[:, list(components.arm)]).all(axis=1).sum()) >= settings.min_frames
        )
        if usable < settings.min_episodes:
            return (
                f"comparing strategies needs at least {plural(settings.min_episodes, 'episode')} of "
                f"{plural(settings.min_frames, 'finite frame')} or more (the dataset has {usable})"
            )
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        result = strategy_groups(dataset, config.strategy)
        if result is None or len(result.strategies) < 2:  # noqa: PLR2004
            return []
        count = len(result.strategies)
        sizes = [len(result.members(k)) for k in range(count)]
        compared = len(result.episodes)
        grouped = sum(sizes)
        rest = compared - grouped
        unit = "°" if result.so101 else " of a typical joint's range"
        gap = result.gap()
        medoids = [result.medoid(k) for k in range(count)]
        joint, difference = self._widest(result, medoids[0], medoids[1])
        which = f"all {compared}" if compared == len(dataset.episodes) else f"{compared} of the"
        detail = (
            f"Compared by dynamic time warping, the shapes of the arm paths ({result.feature}) of {which} "
            "episodes "
            f"fall into {count} well-separated groups of {_and(map(str, sizes))} episodes"
            + (
                f" ({plural(rest, 'more episode')} {'fits' if rest == 1 else 'fit'} none of them)"
                if rest
                else ""
            )
            + f". The closest episodes of different groups are {number(gap / result.scale, 1)} "
            f"times further apart than neighbouring episodes usually are ({self._amount(gap, result.so101)}"
            f"{unit} per point against {self._amount(result.scale, result.so101)}{unit}). "
            + " ".join(
                f"The {_ORDINALS[k] if k < len(_ORDINALS) else f'#{k + 1}'} group (typical episode "
                f"{result.episodes[medoids[k]]}) is {episode_list(result.members(k))}."
                for k in range(count)
            )
            + f" The typical paths of the two largest groups bend apart most in {joint}, by up to "
            f"{self._amount(difference, result.so101)}{unit}. A policy that represents one way of acting "
            "may average the strategies into a path that follows neither."
        )
        minority = sorted(set(result.episodes) - set(result.members(0)))  # other strategies and odd episodes
        fix = (
            f"watch the typical episodes ({_and(str(result.episodes[m]) for m in medoids)}). If only one "
            "strategy is intended, re-record or delete the others; to keep only the largest group: "
            f"{delete_command(dataset.repo_id, dataset.path, minority)}. If several are intended (going "
            "round an obstacle either way, say), keep them, record enough of each, and train a policy that "
            "can represent several modes, such as Diffusion Policy (ACT's latent is fixed at inference, so "
            "it keeps a mode once chosen but does not pick one). "
            "Groups can also come from objects placed in a few separate spots (see D11)."
            + (
                f" D10 compared {compared} of the {len(dataset.episodes)} episodes "
                "(`strategy.max_episodes`), so the others are not named; raise it to judge them all."
                if compared < len(dataset.episodes) and compared >= config.strategy.max_episodes
                else ""
            )
        )
        return [
            self.finding(
                Severity.WARNING,
                f"Episodes follow {count} different strategies",
                detail=detail,
                fix=fix,
                episodes=minority,
            )
        ]

    def _widest(self, result: StrategyGroups, first: int, second: int) -> tuple[str, float]:
        """The joint whose resampled paths differ most between two episodes, and by how much."""
        gaps = np.abs(result.trajectories[first] - result.trajectories[second]).max(axis=0)
        widest = int(np.argmax(gaps))
        return result.names[widest], float(gaps[widest])

    def _amount(self, value: float, so101: bool) -> str:
        return number(value, 1) if so101 else f"{number(value * 100, 1)}%"


def _and(items: Iterable[str]) -> str:
    """`a`, `a and b`, `a, b and c`."""
    words = list(items)
    if len(words) == 1:
        return words[0]
    return f"{', '.join(words[:-1])} and {words[-1]}"
