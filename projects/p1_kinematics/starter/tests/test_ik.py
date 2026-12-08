# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Your ik() on reachable and unreachable targets, with and without a rotation (chapters 4 and 5).

Run from projects/p1_kinematics:  uv run pytest starter/tests -q
"""

import math

import numpy as np
import pytest
from p1.expert import top_down_rotation
from p1.ik import ik
from p1.kinematics import HOME_DEG, LOWER_DEG, UPPER_DEG, fk, frames


@pytest.fixture(scope="module")
def targets() -> list[np.ndarray]:
    """Twenty reachable targets: the TCP of random configurations inside the limits."""
    return [fk(q) for q in np.random.default_rng(4).uniform(LOWER_DEG, UPPER_DEG, size=(20, 5))]


def inside_limits(q: np.ndarray) -> bool:
    return bool(np.all(q >= LOWER_DEG - 1e-9) and np.all(q <= UPPER_DEG + 1e-9))


def test_ik_reaches_reachable_targets_from_home(targets: list[np.ndarray]) -> None:
    misses = []
    for target in targets:
        q = ik(target, HOME_DEG.copy())
        assert q.shape == (5,)
        assert inside_limits(q), f"ik() returned {q}, outside the joint limits"
        error_mm = float(np.linalg.norm(fk(q) - target)) * 1000
        if error_mm > 1.0:
            misses.append(round(error_mm, 1))
    assert not misses, f"{len(misses)} of {len(targets)} targets missed by more than 1 mm: {misses}"


def test_ik_gives_the_same_answer_twice(targets: list[np.ndarray]) -> None:
    np.testing.assert_array_equal(ik(targets[0], HOME_DEG.copy()), ik(targets[0], HOME_DEG.copy()))


def test_ik_returns_its_best_attempt_for_an_unreachable_target() -> None:
    far = np.array([1.0, 0.0, 0.1])  # a metre in front of the base: out of reach
    q = ik(far, HOME_DEG.copy())
    assert q.shape == (5,)
    assert inside_limits(q)
    assert float(np.linalg.norm(fk(q) - far)) < 0.65  # stretched towards it, not left at home


def test_ik_points_the_gripper_straight_down_with_a_rotation_target() -> None:
    try:  # a chapter 5 test: it waits for frames() (TODO 4) instead of failing chapter 4's position-only ik()
        frames(HOME_DEG.copy())
    except NotImplementedError:
        pytest.skip("chapter 5: complete frames() (TODO 4) and ik()'s rotation target (TODO 5) first")
    wanted = top_down_rotation(math.radians(20))
    target = np.array([0.22, 0.05, 0.008])  # a grasp point inside the cube's band, 8 mm above the table
    q = ik(target, np.zeros(5), wanted)
    tcp, _ = frames(q)
    assert float(np.linalg.norm(tcp[:3, 3] - target)) < 0.002
    angle = math.degrees(math.acos(min(1.0, (float(np.trace(tcp[:3, :3].T @ wanted)) - 1) / 2)))
    assert angle < 2.0, f"the TCP frame is {angle:.1f} degrees from the wanted rotation"
