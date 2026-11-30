# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The synthetic dataset generator is deterministic and clean; finding text helpers read well."""

import numpy as np
import pytest

from benchtop_data import diagnose
from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.synthetic import replace_episode, synthetic_dataset


def test_same_seed_same_data_different_seed_different_data() -> None:
    first, again, other = (
        synthetic_dataset(4, seed=3),
        synthetic_dataset(4, seed=3),
        synthetic_dataset(4, seed=4),
    )
    for a, b in zip(first.episodes, again.episodes, strict=True):
        assert all(np.array_equal(a.values[k], b.values[k]) for k in a.values)
    assert not np.array_equal(first.episodes[0].values["action"], other.episodes[0].values["action"])
    assert first.source == "synthetic://so101-pick?seed=3"


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_synthetic_datasets_are_clean(seed: int, fps: float) -> None:
    report = diagnose(synthetic_dataset(12, seed=seed, fps=fps))
    assert [f.severity for f in report.findings] == (["info"] if fps != 30 else [])
    assert report.score == 100


def test_replace_episode_leaves_the_original_alone() -> None:
    dataset = synthetic_dataset(3, seed=0)
    stamps = np.zeros(dataset.episodes[1].length)
    changed = replace_episode(dataset, 1, timestamp=stamps, action=dataset.episodes[1].values["action"] * 0)
    assert changed.episodes[1].timestamp is stamps
    assert not np.array_equal(dataset.episodes[1].values["action"], changed.episodes[1].values["action"])
    assert changed.episodes[0] is dataset.episodes[0]


def test_text_helpers() -> None:
    assert plural(1, "episode") == "1 episode"
    assert plural(2, "stretch", "stretches") == "2 stretches"
    assert episode_list([]) == "no episodes"
    assert episode_list([4]) == "episode 4"
    assert episode_list([9, 3, 7]) == "episodes 3, 7 and 9"
    assert episode_list(list(range(12))) == "episodes 0, 1, 2, 3, 4, 5, 6, 7, … (12 in total)"
    assert number(30.0) == "30"
    assert number(0.125) == "0.12"
    assert number(-1.5) == "\N{MINUS SIGN}1.5"
    assert number(-0.001) == "0"
