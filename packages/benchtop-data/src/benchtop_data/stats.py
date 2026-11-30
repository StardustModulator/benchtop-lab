# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Recompute a feature's statistics from the data the way LeRobot stores them in `meta/stats.json` (D16).

LeRobot keeps, per feature and component, `min`, `max`, `mean`, `std` (population, as `numpy.std`), `count`
and the quantiles `q01`, `q10`, `q50`, `q90` and `q99`. Policies normalise their inputs and outputs with them:
mean and standard deviation (ACT, Diffusion), min and max, or quantiles (π0.5 and other recent VLAs).
"""

from collections.abc import Mapping
from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_data.dataset import DoctorDataset

__all__ = ["BASIC_STATS", "QUANTILES", "data_stats", "dataset_stats"]

type FloatArray = npt.NDArray[np.float64]

BASIC_STATS: Final[tuple[str, ...]] = ("min", "max", "mean", "std")
"""The statistics every LeRobot dataset has."""

QUANTILES: Final[Mapping[str, float]] = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
"""LeRobot's quantile statistics and the probability each stands for."""


def data_stats(dataset: DoctorDataset, feature: str) -> dict[str, FloatArray] | None:
    """Compute a feature's statistics over every loaded episode.

    Args:
        dataset: The dataset.
        feature: A numeric feature with data in every episode.

    Returns:
        Statistic name → per-component array (and `count`, the number of rows); `None` when the feature has
        no rows or a non-finite value (D5 reports those).
    """
    arrays = [values for episode in dataset.episodes if (values := episode.get(feature)) is not None]
    if not arrays:
        return None
    data = np.concatenate(arrays)
    if not len(data) or not np.isfinite(data).all():
        return None
    stats: dict[str, FloatArray] = {
        "min": data.min(axis=0),
        "max": data.max(axis=0),
        "mean": data.mean(axis=0),
        "std": data.std(axis=0),
        "count": np.array([len(data)], np.float64),
    }
    for name, probability in QUANTILES.items():
        stats[name] = np.quantile(data, probability, axis=0)
    return stats


def dataset_stats(dataset: DoctorDataset, features: tuple[str, ...]) -> dict[str, dict[str, FloatArray]]:
    """`data_stats` for several features, leaving out those it cannot compute (e.g. for synthetic data)."""
    return {name: stats for name in features if (stats := data_stats(dataset, name)) is not None}
