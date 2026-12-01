# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The oracles' shared geometry: jaw headings and minimum-jerk segments."""

from __future__ import annotations

import math

import numpy as np
import pytest

from benchtop_sim._oracle_geometry import clear_heading, jaw_heading, segments


def test_jaw_heading_is_the_face_normal_nearest_radial() -> None:
    assert jaw_heading(0.0, math.radians(30.0)) == pytest.approx(0.0)
    assert jaw_heading(0.0, math.radians(50.0)) == pytest.approx(math.pi / 2)
    assert jaw_heading(math.radians(10.0), math.pi) == pytest.approx(math.radians(190.0))


def test_a_far_box_keeps_the_radial_heading() -> None:
    cube = np.array([0.20, 0.0, 0.0])
    assert clear_heading(0.0, cube, np.array([0.40, 0.0, 0.0])) == pytest.approx(0.0)


def test_a_box_beside_the_cube_off_the_jaw_axis_keeps_the_radial_heading() -> None:
    cube = np.array([0.20, 0.0, 0.0])
    assert clear_heading(0.0, cube, np.array([0.20, 0.08, 0.0])) == pytest.approx(0.0)


def test_a_near_box_on_the_jaw_axis_turns_the_jaws_across() -> None:
    # The radial jaw axis (+x) points at a box 8 cm away: an open jaw would hit it, so turn 90 degrees.
    cube = np.array([0.20, 0.0, 0.0])
    heading = clear_heading(0.0, cube, np.array([0.28, 0.0, 0.0]))
    assert abs(math.cos(heading)) == pytest.approx(0.0, abs=1e-12)


def test_segments_visit_every_waypoint_in_order() -> None:
    start = np.zeros(2)
    path = segments(start, [(np.array([1.0, 0.0]), 5), (np.array([1.0, 2.0]), 3)])
    assert path.shape == (8, 2)
    np.testing.assert_allclose(path[4], [1.0, 0.0])
    np.testing.assert_allclose(path[-1], [1.0, 2.0])
