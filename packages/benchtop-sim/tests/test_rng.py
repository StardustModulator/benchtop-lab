# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-concern random streams derived from one episode seed."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_sim.rng import MAX_SEED, STREAMS, RngStreams, check_seed

SEEDS = st.integers(min_value=0, max_value=MAX_SEED)


def _draws(streams: RngStreams) -> dict[str, float]:
    return {name: float(getattr(streams, name).random()) for name in STREAMS}


@settings(derandomize=True, max_examples=50)
@given(SEEDS)
def test_same_seed_gives_identical_streams(seed: int) -> None:
    assert _draws(RngStreams.from_seed(seed)) == _draws(RngStreams.from_seed(seed))


@settings(derandomize=True, max_examples=50)
@given(SEEDS, st.sampled_from(STREAMS), st.integers(min_value=1, max_value=500))
def test_using_one_stream_never_shifts_another(seed: int, busy: str, draws: int) -> None:
    quiet = RngStreams.from_seed(seed)
    noisy = RngStreams.from_seed(seed)
    getattr(noisy, busy).random(draws)
    for name in STREAMS:
        if name != busy:
            assert getattr(quiet, name).random() == getattr(noisy, name).random()


def test_streams_differ_from_each_other_and_across_seeds() -> None:
    values = list(_draws(RngStreams.from_seed(0)).values())
    assert len(set(values)) == len(STREAMS)
    assert _draws(RngStreams.from_seed(0)) != _draws(RngStreams.from_seed(1))


def test_streams_match_seed_sequence_spawn_in_order() -> None:
    # The documented derivation: child i of SeedSequence(seed) seeds the i-th stream with PCG64.
    children = np.random.SeedSequence(42).spawn(len(STREAMS))
    streams = RngStreams.from_seed(42)
    for name, child in zip(STREAMS, children, strict=True):
        assert getattr(streams, name).random() == np.random.Generator(np.random.PCG64(child)).random()
    assert streams.seed == 42


def test_stream_order_is_append_only() -> None:
    # Reordering these would silently change what every recorded seed means.
    assert STREAMS[:5] == ("objects", "joints", "camera", "perturbation", "language")


def test_golden_value_is_stable_across_releases() -> None:
    # Recorded with numpy 2.x: if this changes, every published seed changes meaning.
    streams = RngStreams.from_seed(0)
    assert [int(getattr(streams, name).integers(1_000_000)) for name in STREAMS] == [
        802237,
        662052,
        656380,
        892460,
        174947,
    ]


@pytest.mark.parametrize("seed", [0, 1, MAX_SEED, np.int64(5), np.uint32(7)])
def test_check_seed_accepts_integers_in_range(seed: object) -> None:
    value = check_seed(seed)
    assert isinstance(value, int)
    assert value == int(seed)  # type: ignore[call-overload]


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1, 1.0, "3", True, None])
def test_check_seed_rejects_everything_else(seed: object) -> None:
    with pytest.raises(ValueError, match="episode seed"):
        check_seed(seed)
