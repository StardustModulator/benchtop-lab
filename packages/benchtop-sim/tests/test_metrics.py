# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Motion metrics: path length and RMS joint jerk, batch and streaming."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from benchtop_sim.metrics import MotionTracker, path_length, rms_jerk

DT = 1.0 / 30.0
FINITE = st.floats(min_value=-100.0, max_value=100.0, allow_nan=False)


def test_path_length_of_short_paths_is_zero() -> None:
    assert path_length(np.zeros((0, 3))) == 0.0
    assert path_length([[1.0, 2.0, 3.0]]) == 0.0


def test_path_length_counts_back_and_forth() -> None:
    assert path_length([[0, 0, 0], [1, 0, 0], [0, 0, 0]]) == 2.0


def test_jerk_of_short_or_smooth_trajectories() -> None:
    assert rms_jerk(np.zeros((3, 5)), DT) == 0.0
    t = np.arange(20) * DT
    # Constant velocity and constant acceleration have no jerk.
    assert rms_jerk(np.stack([3 * t, 2 * t**2], axis=1), DT) == pytest.approx(0.0, abs=1e-6)
    # x = t^3 has jerk 6 everywhere.
    assert rms_jerk((t**3)[:, None], DT) == pytest.approx(6.0, rel=1e-6)


def test_twitching_scores_far_higher_than_a_smooth_move() -> None:
    t = np.arange(60) * DT
    smooth = (45 * (1 - np.cos(np.pi * t / t[-1])) / 2)[:, None]
    twitch = smooth + np.where(np.arange(60) % 2, 1.0, -1.0)[:, None]
    assert rms_jerk(twitch, DT) > 100 * rms_jerk(smooth, DT)


@settings(derandomize=True, max_examples=60)
@given(
    hnp.arrays(np.float64, st.tuples(st.integers(1, 30), st.just(3)), elements=FINITE),
    hnp.arrays(np.float64, st.tuples(st.integers(1, 30), st.just(5)), elements=FINITE),
)
def test_streaming_matches_batch(points: npt.NDArray[np.float64], joints: npt.NDArray[np.float64]) -> None:
    n = min(len(points), len(joints))
    points, joints = points[:n], joints[:n]
    tracker = MotionTracker()
    tracker.reset(points[0], joints[0], time=0.0)
    for k in range(1, n):
        tracker.update(points[k], joints[k], time=k * DT)
    assert tracker.path_length_m == pytest.approx(path_length(points), rel=1e-9, abs=1e-9)
    assert tracker.joint_jerk == pytest.approx(rms_jerk(joints, DT), rel=1e-6, abs=1e-6)


def test_reset_starts_a_new_episode() -> None:
    tracker = MotionTracker()
    tracker.reset((0, 0, 0), (0.0,), 0.0)
    for k in range(1, 6):
        tracker.update((k, 0, 0), (float(k**3),), k * DT)
    assert tracker.path_length_m == 5.0
    assert tracker.joint_jerk > 0
    tracker.reset((9, 9, 9), (1.0,), 10.0)
    assert tracker.path_length_m == 0.0
    assert tracker.joint_jerk == 0.0
    tracker.update((9, 9, 10), (1.0,), 10.0 + DT)
    assert tracker.path_length_m == 1.0


@pytest.mark.parametrize("later", [0.0, -0.1])
def test_time_must_advance(later: float) -> None:
    tracker = MotionTracker()
    tracker.reset((0, 0, 0), (0.0,), 0.0)
    with pytest.raises(ValueError, match="simulation time must advance"):
        tracker.update((1, 0, 0), (0.0,), later)
