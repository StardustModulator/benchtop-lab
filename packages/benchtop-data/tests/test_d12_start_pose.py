# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D12 · Start-pose diversity: identical starts are caught; the simulator's ±3° start noise is enough."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_data import DoctorDataset, Finding, Severity, run_checks
from benchtop_data.synthetic import HOME, synthetic_dataset, synthetic_episode


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(10, seed=12)


def _findings(dataset: DoctorDataset) -> list[Finding]:
    return list(run_checks(dataset, only=["D12"]).findings)


def _same_start(dataset: DoctorDataset, start: tuple[float, ...] = HOME) -> DoctorDataset:
    """Every episode starts from `start` (the state adds its 0.05° sensor noise)."""
    rng = np.random.default_rng(0)
    episodes = tuple(synthetic_episode(e.index, rng, start_pose=start) for e in dataset.episodes)
    return replace(dataset, episodes=episodes, declared_frames=sum(e.length for e in episodes))


def test_varied_starts_pass(clean: DoctorDataset) -> None:
    assert _findings(clean) == []


def test_identical_starts_are_found(clean: DoctorDataset) -> None:
    report = run_checks(_same_start(clean), only=["D12"])
    (finding,) = report.findings
    assert (finding.severity, finding.title, finding.episodes) == (
        Severity.WARNING,
        "Every episode starts from the same pose",
        (),
    )
    assert "In all 10 episodes every arm joint's first value varies by less than 0.5°" in finding.detail
    assert "judged from observation.state" in finding.detail
    assert "EnvConfig.joint_noise" in finding.fix
    assert report.checks[0].penalty == pytest.approx(0.2)  # a dataset-wide warning costs the floor


def test_a_dataset_wide_warning_costs_little() -> None:
    labelled = synthetic_dataset(10, seed=12, success_labels=True)
    assert run_checks(_same_start(labelled)).score == 99


def test_one_varied_joint_is_enough(clean: DoctorDataset) -> None:
    same = _same_start(clean)
    rng = np.random.default_rng(1)
    episodes = []
    for episode in same.episodes:
        state = episode.values["observation.state"].copy()
        state[:, 4] += rng.uniform(-2.0, 2.0)  # the wrist roll starts somewhere else each time
        episodes.append(
            replace(episode, values=MappingProxyType({**episode.values, "observation.state": state}))
        )
    assert _findings(replace(same, episodes=tuple(episodes))) == []


def test_the_gripper_does_not_count(clean: DoctorDataset) -> None:
    same = _same_start(clean)
    rng = np.random.default_rng(2)
    episodes = []
    for episode in same.episodes:
        state = episode.values["observation.state"].copy()
        state[:, 5] += rng.uniform(-20.0, 20.0)
        episodes.append(
            replace(episode, values=MappingProxyType({**episode.values, "observation.state": state}))
        )
    assert [f.title for f in _findings(replace(same, episodes=tuple(episodes)))] == [
        "Every episode starts from the same pose"
    ]


def test_the_action_is_used_without_a_state(clean: DoctorDataset) -> None:
    same = _same_start(clean)
    features = {k: v for k, v in same.features.items() if k != "observation.state"}
    (finding,) = _findings(replace(same, features=MappingProxyType(features)))
    assert "judged from action" in finding.detail


def test_skipped_with_too_few_episodes(clean: DoctorDataset) -> None:
    report = run_checks(replace(_same_start(clean), episodes=_same_start(clean).episodes[:2]), only=["D12"])
    assert report.checks[0].status == "skipped"
    assert report.checks[0].skipped_reason == "diversity needs at least 3 episodes"


def test_skipped_without_state_or_action(clean: DoctorDataset) -> None:
    features = {k: v for k, v in clean.features.items() if k not in {"observation.state", "action"}}
    report = run_checks(replace(clean, features=MappingProxyType(features)), only=["D12"])
    assert report.checks[0].skipped_reason == (
        "the dataset has neither a usable observation.state nor action (see D1)"
    )


def test_other_robots_use_relative_units(clean: DoctorDataset) -> None:
    def scaled(dataset: DoctorDataset) -> DoctorDataset:
        episodes = tuple(
            replace(e, values=MappingProxyType({k: v / 180.0 for k, v in e.values.items()}))
            for e in dataset.episodes
        )
        return replace(dataset, robot_type="koch_follower", episodes=episodes)

    assert _findings(scaled(clean)) == []
    (finding,) = _findings(scaled(_same_start(clean)))
    assert "less than 0.5% of its range" in finding.detail


def test_non_finite_starts_are_ignored(clean: DoctorDataset) -> None:
    same = _same_start(clean)
    first = same.episodes[0]
    state = first.values["observation.state"].copy()
    state[0, 0] = np.nan
    episodes = (replace(first, values=MappingProxyType({**first.values, "observation.state": state})),)
    dataset = replace(same, episodes=episodes + same.episodes[1:])
    (finding,) = _findings(dataset)
    assert "In the 9 episodes with a finite first frame (of 10)" in finding.detail
