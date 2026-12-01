# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Route detection (`benchtop_sim.route`) on constructed trajectories: left, right, none, edge cases."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from benchtop_sim.route import (
    ROUTE_CODES,
    ROUTES,
    RouteTracker,
    WallFrame,
    classify_route,
    route_name,
)

HALF = 0.06  # half the wall's length
NEAR, FAR = (-0.06, 0.0), (0.06, 0.0)  # a start and a goal straight across the wall's middle


def around(side: float, *, beyond: float = 0.03, steps: int = 12) -> list[tuple[float, float]]:
    """Near side -> sideways past one end -> across -> back to the middle of the far side, densely sampled."""
    v = side * (HALF + beyond)
    corners = [NEAR, (NEAR[0], v), (FAR[0], v), FAR]
    path: list[tuple[float, float]] = []
    for a, b in itertools.pairwise(corners):
        for t in np.linspace(0.0, 1.0, steps, endpoint=False):
            path.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    path.append(FAR)
    return path


def test_going_around_the_left_end_is_left_and_the_right_end_is_right() -> None:
    assert classify_route(around(+1.0), HALF) == "left"
    assert classify_route(around(-1.0), HALF) == "right"


def test_straight_through_or_over_the_wall_is_none() -> None:
    assert classify_route([NEAR, FAR], HALF) == "none"  # through the middle (or over the top: same plane)
    assert classify_route([NEAR, (0.0, 0.05), FAR], HALF) == "none"  # over the wall near its left end
    assert classify_route([NEAR, (0.0, -0.059), FAR], HALF) == "none"  # just inside the right end


def test_a_path_that_never_crosses_is_none() -> None:
    assert classify_route([NEAR], HALF) == "none"
    assert classify_route([NEAR, (-0.02, 0.2), (-0.001, -0.3), NEAR], HALF) == "none"  # wanders, stays near


def test_the_route_is_decided_where_the_line_is_crossed_not_where_the_steps_land() -> None:
    # Both step ends are far beyond the wall's ends, but the straight segment between them crosses the line
    # u = 0 at v = 0, through the middle of the wall.
    assert classify_route([(-0.05, 0.2), (0.05, -0.2)], HALF) == "none"
    # One end inside the span, the crossing beyond the left end.
    assert classify_route([(-0.01, 0.054), (0.01, 0.074)], HALF) == "left"  # crosses at v = 0.064


def test_the_wall_ends_are_part_of_the_wall() -> None:
    assert classify_route([(-0.01, HALF), (0.01, HALF)], HALF) == "none"  # exactly at the end
    assert classify_route([(-0.01, -HALF), (0.01, -HALF)], HALF) == "none"
    assert classify_route([(-0.01, HALF + 1e-6), (0.01, HALF + 1e-6)], HALF) == "left"
    assert classify_route([(-0.01, -HALF - 1e-6), (0.01, -HALF - 1e-6)], HALF) == "right"


@pytest.mark.parametrize(
    ("v", "route"), [(0.069, "none"), (0.0701, "left"), (-0.069, "none"), (-0.0701, "right"), (0.0, "none")]
)
def test_a_crossing_must_clear_the_end_by_the_margin(v: float, route: str) -> None:
    assert classify_route([(-0.01, v), (0.01, v)], HALF, margin=0.01) == route
    without = "left" if v > HALF else "right" if v < -HALF else "none"
    assert classify_route([(-0.01, v), (0.01, v)], HALF) == without


def test_the_line_itself_counts_as_the_near_side() -> None:
    tracker = RouteTracker(HALF)
    tracker.reset((0.0, 0.1))  # starts on the line, beyond the left end
    assert tracker.update((0.0, 0.1)) == "none"  # still on the line: not across yet
    assert tracker.update((1e-9, 0.1)) == "left"  # the first step past it
    assert tracker.update((0.0, 0.1)) == "none"  # back on the line is back on the near side


def test_coming_back_resets_and_only_the_latest_crossing_counts() -> None:
    back = [*around(+1.0), (0.06, 0.12), (-0.06, 0.12)]  # around the left, then back around the left
    assert classify_route(back, HALF) == "none"
    again = [*back, (-0.06, -0.12), (0.06, -0.12), FAR]  # ... then around the right
    assert classify_route(again, HALF) == "right"
    loop = [*around(+1.0), (0.06, -0.12), (-0.06, -0.12), (-0.06, 0.12), (0.06, 0.12)]  # right, left
    assert classify_route(loop, HALF) == "left"


def test_going_over_after_going_around_is_none() -> None:
    path = [*around(-1.0), (-0.06, 0.0), (0.06, 0.0)]  # around the right, back over the top, over again
    assert classify_route(path, HALF) == "none"


def test_the_tracker_reports_the_route_after_every_step() -> None:
    tracker = RouteTracker(HALF)
    path = around(+1.0)
    tracker.reset(path[0])
    routes = [tracker.update(point) for point in path[1:]]
    first_far = next(i for i, (u, _) in enumerate(path[1:]) if u > 0)
    assert set(routes[:first_far]) == {"none"}
    assert set(routes[first_far:]) == {"left"}
    assert tracker.route == "left"
    tracker.reset(FAR)  # a new path forgets the old route
    assert tracker.update(FAR) == "none"


def test_random_paths_agree_with_a_brute_force_reading() -> None:
    """An independent reading: walk each step in 1000 small pieces, take the first piece on the far side as
    the crossing, and judge it against the end plus a 1 cm margin. Paths that cross within 0.5 mm of a
    threshold are ambiguous at that resolution and skipped."""
    rng = np.random.default_rng(7)
    margin = 0.01
    checked, seen = 0, set()
    for _ in range(200):
        path = np.cumsum(rng.normal(0.0, 0.03, size=(30, 2)), axis=0) + np.array(NEAR)
        expected, ambiguous = "none", False
        for a, b in itertools.pairwise(path):
            far = np.linspace(a, b, 1001)
            on_far_side = far[:, 0] > 0
            if not on_far_side[0] and on_far_side.any():
                v = float(far[int(np.argmax(on_far_side)), 1])
                past = abs(v) - (HALF + margin)
                ambiguous |= abs(past) < 5e-4
                expected = ("left" if v > 0 else "right") if past > 0 else "none"
            elif on_far_side[0] and not on_far_side[-1]:
                expected = "none"
        if not ambiguous:
            assert classify_route(path, HALF, margin) == expected
            checked += 1
            seen.add(expected)
    assert checked >= 190
    assert seen == {"left", "right", "none"}  # the walks exercise every route


def test_route_codes_round_trip() -> None:
    assert ROUTES == ("left", "right", "none")
    assert dict(ROUTE_CODES) == {"left": 1.0, "right": -1.0, "none": 0.0}
    assert [route_name(ROUTE_CODES[r]) for r in ROUTES] == list(ROUTES)
    with pytest.raises(ValueError, match="not a route code"):
        route_name(0.5)


def test_the_wall_frame_turns_world_points_into_u_and_v() -> None:
    frame = WallFrame(centre=(0.2, 0.1), yaw=math.pi / 2, half_length=HALF)  # +u is the world +y
    assert frame.to_local([0.2, 0.15]).round(9).tolist() == [[0.05, 0.0]]
    assert frame.to_local([0.15, 0.1, 0.3]).round(9).tolist() == [[0.0, 0.05]]  # +v is world -x
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y = rng.uniform(-1, 1, 2)
        turned = WallFrame(centre=(float(x), float(y)), yaw=float(rng.uniform(-4, 4)), half_length=0.1)
        u, v, z = rng.uniform(-1, 1, 3)
        world = turned.to_world(u, v, z)
        assert world[2] == z
        np.testing.assert_allclose(turned.to_local(world)[0], (u, v), atol=1e-12)
    points = np.array([[0.2, 0.15, 0.0], [0.15, 0.1, 0.0]])
    assert frame.to_local(points).shape == (2, 2)


@pytest.mark.parametrize("half_length", [0.0, -0.1, math.nan, math.inf])
def test_bad_half_lengths_are_refused(half_length: float) -> None:
    with pytest.raises(ValueError, match="positive number of metres"):
        RouteTracker(half_length)
    with pytest.raises(ValueError, match="positive number of metres"):
        WallFrame(centre=(0.0, 0.0), yaw=0.0, half_length=half_length)


def test_bad_inputs_say_what_is_wrong() -> None:
    with pytest.raises(ValueError, match="margin"):
        RouteTracker(HALF, margin=-0.01)
    with pytest.raises(ValueError, match="margin"):
        classify_route([NEAR], HALF, margin=math.nan)
    with pytest.raises(ValueError, match="finite angle"):
        WallFrame(centre=(0.0, 0.0), yaw=math.nan, half_length=HALF)
    with pytest.raises(ValueError, match="non-empty list"):
        classify_route(np.zeros((0, 2)), HALF)
    with pytest.raises(ValueError, match="non-empty list"):
        classify_route([(0.0, 0.0, 0.0)], HALF)
    tracker = RouteTracker(HALF)
    with pytest.raises(RuntimeError, match=r"call reset\(\)"):
        tracker.update((0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        tracker.reset((math.nan, 0.0))
    tracker.reset(NEAR)
    with pytest.raises(ValueError, match=r"\(u, v\) pair"):
        tracker.update((0.0, 0.0, 0.0))
