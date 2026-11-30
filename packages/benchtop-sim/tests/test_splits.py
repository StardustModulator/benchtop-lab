# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Seed splits: train, val and exam are disjoint by construction, and exam seeds are reproducible."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_sim import EnvConfig
from benchtop_sim.rng import MAX_SEED, check_seed
from benchtop_sim.splits import EXAM_START, SPLITS, VAL_START, SeedSplits
from benchtop_sim.testing import make_reach_env

NAMES = st.text(min_size=1, max_size=24).filter(lambda s: s.strip() != "")
SIZES = st.integers(min_value=1, max_value=VAL_START)
SPLIT_CONFIGS = st.builds(SeedSplits, train_size=SIZES, val_size=SIZES)


@settings(derandomize=True, max_examples=100)
@given(SPLIT_CONFIGS, NAMES, NAMES, st.integers(min_value=1, max_value=200))
def test_the_three_splits_never_share_a_seed(splits: SeedSplits, task: str, salt: str, n: int) -> None:
    train, val, exam = splits.train(task), splits.val(task), splits.exam(task, salt, n)
    # Ranges are disjoint when one ends before the other begins.
    assert train.stop <= val.start
    assert val.stop <= EXAM_START
    assert len(set(exam)) == n
    assert all(EXAM_START <= seed <= MAX_SEED for seed in exam)
    assert not set(exam) & set(range(min(train.stop, 1000)))
    assert [splits.split_of(seed) for seed in exam] == ["exam"] * n
    assert splits.split_of(train[0]) == splits.split_of(train[-1]) == "train"
    assert splits.split_of(val[0]) == splits.split_of(val[-1]) == "val"


@settings(derandomize=True, max_examples=50)
@given(NAMES, NAMES, st.integers(min_value=1, max_value=100), st.integers(min_value=0, max_value=100))
def test_exam_seeds_are_deterministic_and_a_longer_exam_extends_a_shorter_one(
    task: str, salt: str, n: int, extra: int
) -> None:
    splits = SeedSplits()
    exam = splits.exam(task, salt, n)
    assert exam == SeedSplits(train_size=5, val_size=5).exam(task, salt, n)  # sizes do not move the exam
    assert splits.exam(task, salt, n + extra)[:n] == exam


@settings(derandomize=True, max_examples=50)
@given(NAMES, NAMES, NAMES)
def test_salt_and_task_both_change_the_exam(task: str, salt: str, other: str) -> None:
    splits = SeedSplits()
    exam = splits.exam(task, salt, 8)
    if other != salt:
        assert splits.exam(task, other, 8) != exam
    if other != task:
        assert splits.exam(other, salt, 8) != exam


def test_known_exam_seeds_are_stable_across_releases() -> None:
    # A golden value: changing the derivation would silently change every published exam.
    assert SeedSplits().exam("reach", "p0-2026", 3) == [
        7346640140484225192,
        7886761086058138612,
        7153768864782654579,
    ]


def test_salt_and_task_cannot_bleed_into_each_other() -> None:
    splits = SeedSplits()
    assert splits.exam("ab", "c", 4) != splits.exam("a", "bc", 4)
    # Regression: with NUL-joined fields, ("c", "a\0b") and ("b\0c", "a") hashed the same input.
    assert splits.exam("c", "a\0b", 4) != splits.exam("b\0c", "a", 4)


def test_default_sizes_and_ranges() -> None:
    splits = SeedSplits()
    assert splits.train("reach") == range(100_000)
    assert splits.val("reach") == range(VAL_START, VAL_START + 10_000)
    assert splits.train("push") == splits.train("reach")
    assert SPLITS == ("train", "val", "exam")


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (0, "train"),
        (99_999, "train"),
        (100_000, None),
        (VAL_START - 1, None),
        (VAL_START, "val"),
        (VAL_START + 9_999, "val"),
        (VAL_START + 10_000, None),
        (EXAM_START - 1, None),
        (EXAM_START, "exam"),
        (MAX_SEED, "exam"),
        (MAX_SEED + 1, None),
        (-1, None),
    ],
)
def test_split_of_boundaries(seed: int, expected: str | None) -> None:
    assert SeedSplits().split_of(seed) == expected


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_size": 0}, "`train_size` must be an integer in \\[1, 1_000_000_000\\]"),
        ({"train_size": VAL_START + 1}, "`train_size`"),
        ({"val_size": -3}, "`val_size`"),
        ({"val_size": 2.5}, "`val_size`"),
        ({"train_size": True}, "`train_size`"),
    ],
)
def test_invalid_sizes_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SeedSplits(**kwargs)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda s: s.train(""), "the task name must be a non-empty string"),
        (lambda s: s.val("  "), "the task name must be a non-empty string"),
        (lambda s: s.exam("reach", ""), "the exam salt must be a non-empty string"),
        (lambda s: s.exam("reach", "salt", 0), "`n` must be an integer in \\[1, 1_000_000\\]"),
        (lambda s: s.exam("reach", "salt", 1_000_001), "`n` must be an integer"),
        (lambda s: s.exam("reach", "salt", True), "`n` must be an integer"),
        (lambda s: s.split_of(1.0), "a seed must be an integer"),
        (lambda s: s.split_of(False), "a seed must be an integer"),
    ],
)
def test_invalid_arguments_explain_themselves(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call(SeedSplits())


def test_every_split_seeds_an_episode() -> None:
    splits = SeedSplits()
    env = make_reach_env(EnvConfig(cameras=()))
    for seed in (splits.train("reach")[0], splits.val("reach")[-1], *splits.exam("reach", "s07", 2)):
        assert check_seed(seed) == seed
        obs, info = env.reset(seed=seed)
        assert not info["is_success"]
        assert obs["agent_pos"].shape == (6,)
