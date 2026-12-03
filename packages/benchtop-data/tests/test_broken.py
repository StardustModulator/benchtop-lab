# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Broken-dataset fixtures: each planted problem is found by exactly its intended check (ADR-019, ADR-041)."""

import random

import numpy as np
import pytest

from benchtop_data import DoctorReport, Severity, diagnose
from benchtop_data.broken import PROBLEMS, WORKSPACE, BrokenDataset, BrokenDatasetError, Need, broken_dataset
from benchtop_data.dataset import ACTION, STATE

VIDEO_EPISODES = 10


def _report(broken: BrokenDataset) -> DoctorReport:
    return diagnose(broken.dataset, config=broken.config)


def _matches(broken: BrokenDataset, report: DoctorReport) -> list[str]:
    """What differs between the planted problems and the findings (empty when they agree exactly)."""
    problems = []
    planted = {p.problem.check_id: p for p in broken.planted}
    for finding in report.findings:
        if finding.check_id not in planted:
            problems.append(f"unexpected {finding.check_id} {finding.severity}: {finding.title}")
    for check_id, plant in planted.items():
        found = [f for f in report.findings_for(check_id) if f.severity is not Severity.INFO]
        # one finding, or one per feature (D1 reports state and action separately), all of the planted kind
        if not found or {f.severity for f in found} != {plant.problem.severity}:
            problems.append(f"{plant.problem.name}: {[(f.severity, f.title) for f in found]}")
        elif {f.episodes for f in found} != {plant.episodes}:
            problems.append(
                f"{plant.problem.name}: names {[f.episodes for f in found]}, planted {plant.episodes}"
            )
    return problems


def _episodes(problem: str) -> int:
    return VIDEO_EPISODES if PROBLEMS[problem].video else 20


@pytest.mark.parametrize(
    "needs",
    [(), ("positions",), ("reference",), ("video",)],
    ids=["plain", "positions", "reference", "video"],
)
def test_the_clean_dataset_has_no_findings(needs: tuple[Need, ...]) -> None:
    broken = broken_dataset(n_episodes=VIDEO_EPISODES if needs == ("video",) else 20, needs=needs)
    report = _report(broken)
    assert broken.planted == ()
    assert report.findings == ()
    assert report.score == 100
    ran = {c.check_id for c in report.checks if c.status.value != "skipped"}
    expected = {"positions": "D11", "reference": "D17", "video": "D13"}
    assert all(expected[need] in ran for need in needs)


# Filming takes seconds: one camera problem runs by default, the others in the slow suite.
FAST = [
    pytest.param(name, marks=pytest.mark.slow) if name in {"camera-moved", "frozen-frames"} else name
    for name in PROBLEMS
]


@pytest.mark.parametrize("name", FAST)
def test_each_problem_is_found_by_exactly_its_check(name: str) -> None:
    broken = broken_dataset(name, n_episodes=_episodes(name), seed=1)
    report = _report(broken)
    assert _matches(broken, report) == []
    (plant,) = broken.planted
    assert plant.problem is PROBLEMS[name]
    assert len(plant.episodes) in {plant.problem.episodes, 0, len(broken.dataset.episodes)}
    assert report.score is not None
    assert report.score < 100


def test_problems_are_listed_in_check_order_with_one_line_summaries() -> None:
    numbers = [int(p.check_id[1:]) for p in PROBLEMS.values()]
    assert numbers == sorted(numbers)
    assert {p.check_id for p in PROBLEMS.values()} == {f"D{k}" for k in range(1, 18)}
    for problem in PROBLEMS.values():
        assert problem.summary.endswith(".")
        assert "\n" not in problem.summary
        assert problem.severity in {Severity.ERROR, Severity.WARNING}


def test_folders_hold_every_problem_except_cameras_and_dropped_frames() -> None:
    memory = {name for name, p in PROBLEMS.items() if not p.writable}
    assert memory == {"dropped-frames", "camera-moved", "exposure-jump", "frozen-frames"}


def test_the_same_seed_gives_the_same_dataset_and_another_seed_does_not() -> None:
    first = broken_dataset("idle-start", "jittery-actions", seed=4)
    again = broken_dataset("idle-start", "jittery-actions", seed=4)
    other = broken_dataset("idle-start", "jittery-actions", seed=5)
    assert [p.episodes for p in first.planted] == [p.episodes for p in again.planted]
    for a, b in zip(first.dataset.episodes, again.dataset.episodes, strict=True):
        np.testing.assert_array_equal(a.values[ACTION], b.values[ACTION])
    assert not np.array_equal(
        first.dataset.episodes[0].values[STATE], other.dataset.episodes[0].values[STATE]
    )


def test_problems_go_into_separate_episodes_and_are_all_found() -> None:
    broken = broken_dataset(
        "abandoned-episode", "idle-start", "stale-stats", "gripper-chatter", "failed-episodes", seed=7
    )
    episodes = [set(p.episodes) for p in broken.planted if not p.problem.names_every_episode]
    assert sum(len(e) for e in episodes) == len(set().union(*episodes))
    report = _report(broken)
    assert _matches(broken, report) == []
    assert [p.episodes for p in broken.planted][2] == ()  # dataset-wide


def test_a_habit_names_every_episode() -> None:
    broken = broken_dataset("lagging-actions", "gripper-chatter", seed=7)
    assert broken.planted[0].episodes == tuple(range(20))
    assert _matches(broken, _report(broken)) == []


def test_the_label_names_the_seed_and_the_problems() -> None:
    broken = broken_dataset("stale-stats", seed=9)
    assert broken.dataset.source == "synthetic://so101-pick?seed=9&broken=stale-stats"
    assert broken.seed == 9
    assert broken_dataset(seed=9).dataset.source == "synthetic://so101-pick?seed=9"


def test_object_positions_come_with_their_area() -> None:
    broken = broken_dataset(needs=("positions",))
    assert broken.config.coverage.area == WORKSPACE
    assert broken_dataset().config.coverage.area is None


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (("no-such-problem",), "unknown problem 'no-such-problem'; choose from: renamed-joints"),
        (("idle-start", "idle-start"), "each problem can be planted once"),
        (("wrong-fps", "dropped-frames"), "wrong-fps and dropped-frames are both found by D2"),
        (("renamed-joints", "idle-start"), "renamed-joints stops most other checks"),
        (("stale-stats", "wrong-fps"), "wrong-fps changes what every timing-based check measures"),
        (("mixed-strategies", "frozen-frames"), "cannot be combined with camera problems"),
        (
            ("flipped-gripper", "abandoned-episode"),
            "flipped-gripper is reported in every episode, but abandoned",
        ),
    ],
)
def test_impossible_combinations_are_refused(names: tuple[str, ...], message: str) -> None:
    with pytest.raises(BrokenDatasetError, match=message) as raised:
        broken_dataset(*names)
    assert raised.value.kind == ("unknown" if names[0] == "no-such-problem" else "combination")


def test_too_few_episodes_are_refused() -> None:
    with pytest.raises(BrokenDatasetError, match="9 episodes are too few: use at least 10") as raised:
        broken_dataset(n_episodes=9)
    assert (raised.value.kind, raised.value.needed) == ("episodes", 10)
    with pytest.raises(BrokenDatasetError, match="use at least 16") as raised:
        broken_dataset("idle-start", "mixed-strategies", n_episodes=15)
    assert raised.value.needed == 16
    assert isinstance(raised.value, ValueError)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(PROBLEMS))
def test_each_problem_is_found_exactly_for_many_seeds(name: str) -> None:
    # three more seeds keep CI's slow job inside its time limit; seeds 2-9 were run locally for ADR-041
    for seed in range(2, 5):
        broken = broken_dataset(name, n_episodes=_episodes(name), seed=seed)
        assert _matches(broken, _report(broken)) == [], f"seed {seed}"


@pytest.mark.slow
def test_random_triples_are_each_found_exactly() -> None:
    names = [n for n in PROBLEMS if n not in {"renamed-joints", "wrong-fps"}]
    chooser = random.Random(35)  # noqa: S311  (choosing test cases, not secrets)
    tried = 0
    while tried < 12:  # 30 were run locally for ADR-041
        combo = chooser.sample(names, 3)
        checks = {PROBLEMS[n].check_id for n in combo}
        video = any(PROBLEMS[n].video for n in combo)
        habit = any(PROBLEMS[n].names_every_episode for n in combo)
        reshaping = {"abandoned-episode", "idle-start"} & set(combo)
        if len(checks) < 3 or ("mixed-strategies" in combo and video) or (habit and reshaping):
            continue
        broken = broken_dataset(*combo, seed=tried)
        assert _matches(broken, _report(broken)) == [], (combo, tried)
        tried += 1
