# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`data_stats` refuses features it cannot summarise honestly and matches numpy on the ones it can."""

import numpy as np
import pytest

from benchtop_data import DoctorDataset
from benchtop_data.dataset import ACTION, STATE
from benchtop_data.stats import BASIC_STATS, QUANTILES, data_stats, dataset_stats
from benchtop_data.synthetic import replace_episode, synthetic_dataset


@pytest.fixture(scope="module")
def dataset() -> DoctorDataset:
    return synthetic_dataset(3, seed=11)


def test_a_feature_no_episode_has_gives_none(dataset: DoctorDataset) -> None:
    assert data_stats(dataset, "observation.not_recorded") is None


def test_a_feature_with_no_rows_gives_none(dataset: DoctorDataset) -> None:
    empty = dataset
    for position in range(len(dataset.episodes)):
        empty = replace_episode(empty, position, **{STATE: np.empty((0, 6), np.float64)})
    assert data_stats(empty, STATE) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_non_finite_value_gives_none(dataset: DoctorDataset, bad: float) -> None:
    values = np.array(dataset.episodes[1].values[ACTION], np.float64, copy=True)
    values[2, 3] = bad
    broken = replace_episode(dataset, 1, **{ACTION: values})
    assert data_stats(broken, ACTION) is None
    # dataset_stats leaves the broken feature out but keeps the good one.
    assert set(dataset_stats(broken, (ACTION, STATE))) == {STATE}


def test_statistics_match_numpy_over_all_episodes(dataset: DoctorDataset) -> None:
    stats = data_stats(dataset, STATE)
    assert stats is not None
    data = np.concatenate([episode.values[STATE] for episode in dataset.episodes])
    assert set(stats) == {*BASIC_STATS, "count", *QUANTILES}
    np.testing.assert_allclose(stats["mean"], data.mean(axis=0))
    np.testing.assert_allclose(stats["std"], data.std(axis=0))  # population std, as LeRobot stores
    np.testing.assert_allclose(stats["q50"], np.median(data, axis=0))
    assert stats["count"].tolist() == [len(data)]
    assert (stats["min"] <= stats["q01"]).all()
    assert (stats["q99"] <= stats["max"]).all()
