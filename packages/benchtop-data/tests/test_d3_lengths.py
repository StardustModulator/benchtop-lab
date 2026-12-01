# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D3 · Episode length outliers: robust statistics flag abandoned and overly long episodes, and only those."""

from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_data import DoctorDataset, EpisodeData, Finding, Severity, run_checks
from benchtop_data.checks.lengths import length_outliers
from benchtop_data.synthetic import synthetic_dataset

type FindingsOf = Callable[[DoctorDataset, str], list[Finding]]


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


@pytest.fixture
def findings_of() -> FindingsOf:
    """Run one check and return its findings (the report is validated on the way)."""
    return lambda dataset, check_id: list(run_checks(dataset, only=[check_id]).findings)


def _resized(episode: EpisodeData, frames: int) -> EpisodeData:
    """Cut an episode short, or extend it by holding the last frame."""
    rows = np.minimum(np.arange(frames), episode.length - 1)
    return replace(
        episode,
        declared_length=frames,
        timestamp=np.arange(frames) / 30.0,
        frame_index=np.arange(frames),
        values=MappingProxyType({name: array[rows] for name, array in episode.values.items()}),
    )


def _lengths(dataset: DoctorDataset, changes: dict[int, int]) -> DoctorDataset:
    episodes = tuple(_resized(e, changes[e.index]) if e.index in changes else e for e in dataset.episodes)
    return replace(dataset, episodes=episodes, declared_frames=sum(e.length for e in episodes))


def _titles(findings: list[Finding]) -> list[str]:
    return [f.title for f in findings]


def test_clean_dataset_passes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    lengths = [e.length for e in clean.episodes]
    assert max(lengths) > 1.4 * min(lengths)  # the natural spread is not flagged
    assert findings_of(clean, "D3") == []


def test_abandoned_and_overlong_episodes(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(_lengths(clean, {4: 40, 11: 900}), "D3")
    assert [(f.title, f.episodes) for f in findings] == [
        ("Unusually short episodes (abandoned?)", (4,)),
        ("Unusually long episodes", (11,)),
    ]
    assert all(f.severity is Severity.WARNING for f in findings)
    assert "900 frames" in findings[1].detail
    assert "median" in findings[1].detail


def test_very_short_episodes_are_flagged_once(clean: DoctorDataset, findings_of: FindingsOf) -> None:
    findings = findings_of(_lengths(clean, {3: 12}), "D3")
    assert _titles(findings) == ["Episodes shorter than 1\u00a0s"]
    assert findings[0].episodes == (3,)


@pytest.mark.parametrize("frames", [0, 1])
def test_empty_and_single_frame_episodes_are_errors(
    clean: DoctorDataset, findings_of: FindingsOf, frames: int
) -> None:
    findings = findings_of(_lengths(clean, {5: frames}), "D3")
    assert findings[0].title == "Empty or single-frame episodes"
    assert findings[0].severity is Severity.ERROR
    assert findings[0].episodes == (5,)


def test_few_episodes_get_an_info_instead_of_statistics(findings_of: FindingsOf) -> None:
    dataset = synthetic_dataset(3, seed=3)
    findings = findings_of(_lengths(dataset, {0: 600}), "D3")
    assert [(f.severity, f.title) for f in findings] == [
        (Severity.INFO, "Too few episodes to look for length outliers")
    ]


def test_identical_lengths_with_one_slightly_different(findings_of: FindingsOf) -> None:
    dataset = synthetic_dataset(10, seed=4)
    dataset = _lengths(dataset, {e.index: 100 for e in dataset.episodes} | {3: 110})
    assert findings_of(dataset, "D3") == []  # MAD is 0, but 10% is within the relative tolerance
    flagged = findings_of(_lengths(dataset, {3: 160}), "D3")
    assert [(f.title, f.episodes) for f in flagged] == [("Unusually long episodes", (3,))]


def test_length_outliers_function() -> None:
    lengths = [100, 104, 98, 101, 97, 103, 99, 30, 400]
    short, long = length_outliers(lengths, robust_z=3.5, min_relative_deviation=0.25)
    assert (short, long) == ([7], [8])
    assert length_outliers([100] * 6, robust_z=3.5, min_relative_deviation=0.25) == ([], [])


def test_bimodal_lengths_are_not_outliers(findings_of: FindingsOf) -> None:
    dataset = synthetic_dataset(12, seed=5)
    halves = {e.index: (90 if e.index % 2 else 150) for e in dataset.episodes}
    assert findings_of(_lengths(dataset, halves), "D3") == []


def test_detail_numbers_and_lengths_match_the_episodes_named(
    clean: DoctorDataset, findings_of: FindingsOf
) -> None:
    """Review S31: whole numbers lost their zeros; the short-episode text listed a brief episode's length."""
    findings = findings_of(_lengths(clean, {3: 12, 4: 40, 11: 900}), "D3")
    by_title = {f.title: f for f in findings}
    brief = by_title["Episodes shorter than 1\u00a0s"]
    assert brief.episodes == (3,)
    assert brief.detail.startswith("episode 3 lasts fewer than 30 frames")
    short = by_title["Unusually short episodes (abandoned?)"]
    assert short.episodes == (4,)
    assert short.detail.startswith("episode 4: 40 frames; the median is ")
    median = int(
        np.median([e.length for e in _lengths(clean, {3: 12, 4: 40, 11: 900}).episodes if e.length >= 2])
    )
    assert f"the median is {median} frames" in short.detail
    assert short.fix.count("lerobot-edit-dataset --repo_id 'local/so101-pick") == 1
    assert "--new_repo_id" in short.fix
    assert '--operation.episode_indices "[4]"' in short.fix
