# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D10 · Strategy consistency: mixed strategies are found; a continuum of targets and odd episodes are not."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_data import DoctorConfig, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks._text import number
from benchtop_data.checks.strategy import strategy_groups
from benchtop_data.config import StrategyConfig
from benchtop_data.synthetic import replace_episode, synthetic_dataset

ACTION = "action"
STATE = "observation.state"


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, config=config, only=["D10"]).findings)


def _either_side(n: int = 20, seed: int = 0, degrees: float = 60.0) -> DoctorDataset:
    """Odd episodes swing left on the way to the object, even ones right: two strategies, half each."""
    return synthetic_dataset(n, seed=seed, detours={i: degrees if i % 2 else -degrees for i in range(n)})


@pytest.mark.parametrize("seed", range(6))
def test_clean_datasets_have_one_strategy(seed: int) -> None:
    assert _findings(synthetic_dataset(20, seed=seed)) == []


def test_two_routes_are_found_with_their_episodes() -> None:
    report = run_checks(_either_side(), only=["D10"])
    (finding,) = report.findings
    assert (finding.severity, finding.title) == (Severity.WARNING, "Episodes follow 2 different strategies")
    assert finding.episodes == tuple(range(1, 20, 2))  # the second group: everything outside the largest
    assert "all 20 episodes fall into 2 well-separated groups of 10 and 10 episodes" in finding.detail
    assert "bend apart most in shoulder_pan.pos" in finding.detail
    assert "The first group (typical episode " in finding.detail
    assert "lerobot-edit-dataset" in finding.fix
    assert '--operation.episode_indices "[1, 3, 5, 7, 9, 11, 13, 15, 17, 19]"' in finding.fix
    assert "Diffusion Policy" in finding.fix
    assert report.checks[0].penalty == pytest.approx(0.2 + 0.8 * 10 / 20)


def test_a_minority_strategy_is_named_alone() -> None:
    dataset = synthetic_dataset(
        20, seed=1, detours={i: 60.0 if i in {2, 5, 9, 14} else -60.0 for i in range(20)}
    )
    (finding,) = _findings(dataset)
    assert finding.episodes == (2, 5, 9, 14)
    assert "groups of 16 and 4 episodes" in finding.detail


def test_three_strategies() -> None:
    swings = {i: (-90.0, 0.0, 90.0)[i % 3] for i in range(30)}
    (finding,) = _findings(synthetic_dataset(30, seed=2, detours=swings))
    assert finding.title == "Episodes follow 3 different strategies"
    assert "The third group" in finding.detail
    assert len(finding.episodes) == 20


@pytest.mark.parametrize("seed", range(4))
def test_one_odd_episode_is_not_a_strategy(seed: int) -> None:
    """An outlier is D3's or D7's business; a strategy needs `min_group` = 3 episodes."""
    assert _findings(synthetic_dataset(20, seed=seed, detours={7: 120.0})) == []


def test_two_odd_episodes_are_not_a_strategy_either() -> None:
    assert _findings(synthetic_dataset(20, seed=3, detours={4: 90.0, 11: 90.0})) == []


def test_a_small_swing_is_within_the_continuum() -> None:
    """Swinging out by 10° either way changes the path less than the targets do: no strategy."""
    assert _findings(_either_side(degrees=10.0)) == []


def test_identical_episodes_are_one_strategy() -> None:
    clean = synthetic_dataset(8, seed=4)
    first = clean.episodes[0]
    episodes = tuple(replace(first, index=i) for i in range(8))
    assert _findings(replace(clean, episodes=episodes)) == []


def test_two_spots_with_tiny_differences_stay_below_the_gap_floor() -> None:
    """Near-identical simulated episodes in two groups 2° apart: closer than `strategy.min_gap_deg`."""
    clean = synthetic_dataset(8, seed=4)
    episodes = []
    for i in range(8):
        base = clean.episodes[0]
        action = base.values[ACTION].copy()
        reach = len(action) // 2
        action[:reach, 0] += (2.0 if i % 2 else 0.0) * np.sin(np.linspace(0, np.pi, reach)) ** 2
        episodes.append(replace(base, index=i, values=MappingProxyType({**base.values, ACTION: action})))
    assert _findings(replace(clean, episodes=tuple(episodes))) == []


def test_the_state_is_used_without_an_action() -> None:
    dataset = _either_side()
    features = {k: v for k, v in dataset.features.items() if k != ACTION}
    episodes = tuple(
        replace(e, values=MappingProxyType({k: v for k, v in e.values.items() if k != ACTION}))
        for e in dataset.episodes
    )
    (finding,) = _findings(replace(dataset, features=MappingProxyType(features), episodes=episodes))
    assert "(observation.state)" in finding.detail


def test_non_finite_frames_are_dropped() -> None:
    dataset = _either_side()
    action = dataset.episodes[3].values[ACTION].copy()
    action[10:14] = np.nan
    (finding,) = _findings(replace_episode(dataset, 3, action=action))
    assert 3 in finding.episodes


def test_episodes_that_are_too_short_are_left_out() -> None:
    dataset = _either_side()
    short = replace_episode(dataset, 5, action=dataset.episodes[5].values[ACTION][:4])
    result = strategy_groups(short, StrategyConfig())
    assert result is not None
    assert 5 not in result.episodes
    (finding,) = _findings(short)
    assert "of 19 of the 20 episodes" not in finding.detail
    assert "the arm paths (action) of 19 of the episodes" in finding.detail


def test_large_datasets_are_judged_from_an_even_spread_of_episodes() -> None:
    config = DoctorConfig(strategy=StrategyConfig(max_episodes=10))
    result = strategy_groups(_either_side(30), config.strategy)
    assert result is not None
    assert result.episodes == (0, 3, 6, 10, 13, 16, 19, 23, 26, 29)
    (finding,) = _findings(_either_side(30), config)
    assert "of 10 of the episodes" in finding.detail


def _robot(dataset: DoctorDataset, scale: float) -> DoctorDataset:
    """The same data as another robot in unknown units (each value times `scale`, no names)."""
    spec = FeatureSpec(dtype="float32", shape=(6,), names=None)
    features = {**dataset.features, ACTION: spec, STATE: spec}
    episodes = tuple(
        replace(
            e,
            values=MappingProxyType(
                {**e.values, ACTION: e.values[ACTION] * scale, STATE: e.values[STATE] * scale}
            ),
        )
        for e in dataset.episodes
    )
    return replace(dataset, robot_type="other_arm", features=MappingProxyType(features), episodes=episodes)


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_other_robots_are_compared_in_fractions_of_each_joint_range(scale: float) -> None:
    (finding,) = _findings(_robot(_either_side(), scale))
    assert finding.episodes == tuple(range(1, 20, 2))
    assert "% of a typical joint's range per point" in finding.detail
    assert _findings(_robot(synthetic_dataset(20, seed=0), scale)) == []


def test_a_robot_whose_arm_never_moves_has_nothing_to_compare() -> None:
    dataset = _robot(synthetic_dataset(8, seed=0), 1.0)
    episodes = tuple(
        replace(e, values=MappingProxyType({**e.values, ACTION: np.zeros_like(e.values[ACTION])}))
        for e in dataset.episodes
    )
    assert strategy_groups(replace(dataset, episodes=episodes), StrategyConfig()) is None


def test_skipped_with_too_few_episodes() -> None:
    report = run_checks(synthetic_dataset(5, seed=0), only=["D10"])
    assert report.checks[0].status == "skipped"
    assert report.checks[0].skipped_reason == (
        "comparing strategies needs at least 6 episodes of 10 finite frames or more (the dataset has 5)"
    )


def test_skipped_without_motion_features() -> None:
    dataset = synthetic_dataset(8, seed=0)
    features = {k: v for k, v in dataset.features.items() if k not in {ACTION, STATE}}
    report = run_checks(replace(dataset, features=MappingProxyType(features)), only=["D10"])
    assert (
        report.checks[0].skipped_reason == f"the dataset has neither a usable {ACTION} nor {STATE} (see D1)"
    )


def test_skipped_when_the_only_component_is_a_gripper() -> None:
    dataset = synthetic_dataset(8, seed=0)
    spec = FeatureSpec(dtype="float32", shape=(1,), names=("gripper",))
    episodes = tuple(
        replace(e, values=MappingProxyType({ACTION: e.values[ACTION][:, 5:], STATE: e.values[STATE][:, 5:]}))
        for e in dataset.episodes
    )
    features = {**dataset.features, ACTION: spec, STATE: spec}
    report = run_checks(
        replace(dataset, robot_type="other", features=MappingProxyType(features), episodes=episodes),
        only=["D10"],
    )
    assert report.checks[0].skipped_reason == "action has no arm joints"


@pytest.mark.slow
def test_false_alarms_are_rare_on_clean_data_and_two_routes_are_found() -> None:
    """The ADR's figures: no false alarm in 300 clean datasets; routes ±60° apart found every time."""
    alarms = sum(bool(_findings(synthetic_dataset(n, seed=seed))) for n in (8, 20, 60) for seed in range(100))
    assert alarms == 0
    found = sum(bool(_findings(_either_side(20, seed=seed))) for seed in range(100))
    assert found == 100


def test_odd_episodes_beside_two_strategies_are_named_and_deleted_too() -> None:
    """Review S33: episodes in no strategy group are outside the largest group as well."""
    swings = {i: 60.0 if i % 2 else -60.0 for i in range(20)} | {4: 150.0, 6: 150.0}
    (finding,) = _findings(synthetic_dataset(20, seed=0, detours=swings))
    assert "(2 more episodes fit none of them)" in finding.detail
    assert "groups of 10 and 8 episodes" in finding.detail  # the odd route is now the largest
    assert finding.episodes == tuple(range(0, 20, 2))  # the even route and the two odd episodes 4 and 6
    assert '"[0, 2, 4, 6, 8, 10, 12, 14, 16, 18]"' in finding.fix


def test_duplicated_episodes_do_not_hide_strategies() -> None:
    """Review S33: with every episode saved twice the nearest neighbour is a copy; copies are ignored."""
    dataset = _either_side()
    doubled = tuple(replace(e, index=i) for i, e in enumerate(dataset.episodes + dataset.episodes))
    (finding,) = _findings(replace(dataset, episodes=doubled, declared_episodes=40))
    assert "groups of 20 and 20 episodes" in finding.detail


def test_the_numbers_in_the_detail_are_the_comparison() -> None:
    dataset = _either_side()
    result = strategy_groups(dataset, StrategyConfig())
    assert result is not None
    (finding,) = _findings(dataset)
    gap = result.gap()
    assert f"are {number(gap / result.scale, 1)} times further apart" in finding.detail
    assert f"({number(gap, 1)}° per point against {number(result.scale, 1)}°)" in finding.detail
    first, second = result.medoid(0), result.medoid(1)
    widest = np.abs(result.trajectories[first] - result.trajectories[second]).max(axis=0)
    assert (
        f"bend apart most in shoulder_pan.pos, by up to {number(float(widest.max()), 1)}°" in finding.detail
    )
    assert int(np.argmax(widest)) == 0
    assert f"(typical episode {result.episodes[first]}) is episodes" in finding.detail


def test_a_missing_gripper_does_not_stop_the_comparison() -> None:
    """Review S33: only the arm joints need finite frames, in the skip rule as in the comparison."""
    dataset = _either_side()
    for i in range(20):
        action = dataset.episodes[i].values[ACTION].copy()
        action[:, 5] = np.nan
        dataset = replace_episode(dataset, i, action=action)
    (finding,) = _findings(dataset)
    assert finding.title == "Episodes follow 2 different strategies"


def test_a_sampled_dataset_says_who_was_not_judged() -> None:
    (finding,) = _findings(_either_side(30), DoctorConfig(strategy=StrategyConfig(max_episodes=10)))
    assert "D10 compared 10 of the 30 episodes (`strategy.max_episodes`)" in finding.fix
    assert "D10 compared" not in _findings(_either_side())[0].fix
