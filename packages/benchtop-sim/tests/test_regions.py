# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace regions: sectors, the extrapolation ring and sampling."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_sim.regions import REGIONS, Sector, Workspace
from benchtop_sim.tasks.reach import REACH_WORKSPACE

INNER = Sector(radius=(0.16, 0.28), yaw_deg=(-35.0, 35.0), height=(0.04, 0.14))
OUTER = Sector(radius=(0.12, 0.33), yaw_deg=(-55.0, 55.0), height=(0.03, 0.18))
WS = Workspace(in_distribution=INNER, outer=OUTER)
COORD = st.floats(min_value=-0.5, max_value=0.5, allow_nan=False)
SEEDS = st.integers(min_value=0, max_value=2**32)


def test_sector_normalises_to_float_tuples_and_defaults_its_origin() -> None:
    sector = Sector(radius=[0, 1], yaw_deg=[-90, 90], height=[0, 0])  # type: ignore[arg-type]
    assert sector.radius == (0.0, 1.0)
    assert sector.height == (0.0, 0.0)
    assert sector.origin == (0.0, 0.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"radius": (0.3, 0.1)}, "`radius` must satisfy low < high"),
        ({"radius": (0.1, 0.1)}, "`radius` must satisfy low < high"),
        ({"radius": (0.1,)}, "`radius` must be two finite numbers"),
        ({"radius": (0.1, math.inf)}, "`radius` must be two finite numbers"),
        ({"radius": (-0.1, 0.1)}, "`radius` must not be negative"),
        ({"yaw_deg": (-200.0, 0.0)}, "`yaw_deg` must lie within \\[-180, 180\\]"),
        ({"yaw_deg": (10.0, -10.0)}, "`yaw_deg` must satisfy low < high"),
        ({"height": (0.2, 0.1)}, "`height` must satisfy low < high"),
        ({"origin": (0.0,)}, "`origin` must be two finite numbers"),
        ({"origin": (0.0, math.nan)}, "`origin` must be two finite numbers"),
    ],
)
def test_malformed_sectors_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    fields: dict[str, Any] = {"radius": (0.1, 0.2), "yaw_deg": (-10.0, 10.0), "height": (0.0, 0.1)}
    fields.update(kwargs)
    with pytest.raises(ValueError, match=message):
        Sector(**fields)


@pytest.mark.parametrize(
    ("point", "inside"),
    [
        ((0.22, 0.0, 0.08), True),
        ((0.16, 0.0, 0.04), True),  # every boundary is included
        ((0.28 * math.cos(math.radians(35)), 0.28 * math.sin(math.radians(35)), 0.14), True),
        ((0.15, 0.0, 0.08), False),  # too close
        ((0.29, 0.0, 0.08), False),  # too far
        ((0.0, 0.22, 0.08), False),  # wrong direction
        ((-0.22, 0.0, 0.08), False),  # behind the arm
        ((0.22, 0.0, 0.03), False),  # too low
        ((0.22, 0.0, 0.15), False),  # too high
        ((0.22, 0.0), True),  # a 2-D point skips the height check
    ],
)
def test_sector_membership(point: tuple[float, ...], inside: bool) -> None:
    assert INNER.contains(point) is inside


def test_a_sector_around_its_own_axis_contains_the_axis() -> None:
    disc = Sector(radius=(0.0, 0.1), yaw_deg=(-10.0, 10.0), height=(0.0, 0.0), origin=(0.5, 0.5))
    assert disc.contains((0.5, 0.5, 0.0))  # r = 0 has no direction, so any yaw range includes it
    assert disc.contains((0.55, 0.5, 0.0))
    assert not disc.contains((0.5, 0.55, 0.0))


@settings(derandomize=True, max_examples=50)
@given(SEEDS)
def test_sector_samples_lie_inside(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(20):
        point = INNER.sample(rng)
        assert point.shape == (3,)
        assert INNER.contains(point)


def test_sector_sampling_is_uniform_in_area() -> None:
    sector = Sector(radius=(0.0, 1.0), yaw_deg=(-90.0, 90.0), height=(0.0, 0.0))
    rng = np.random.default_rng(0)
    radii = np.hypot(*np.array([sector.sample(rng)[:2] for _ in range(4000)]).T)
    # Half the area of a unit disc lies within r = 1/sqrt(2); uniform-in-radius would put 71% there.
    assert np.mean(radii <= 1 / math.sqrt(2)) == pytest.approx(0.5, abs=0.03)


def test_a_flat_sector_samples_on_its_height() -> None:
    flat = Sector(radius=(0.1, 0.2), yaw_deg=(-10.0, 10.0), height=(0.015, 0.015))
    assert flat.sample(np.random.default_rng(1))[2] == 0.015


def test_covers() -> None:
    assert OUTER.covers(INNER)
    assert not INNER.covers(OUTER)
    assert OUTER.covers(OUTER)
    shifted = Sector(radius=INNER.radius, yaw_deg=INNER.yaw_deg, height=INNER.height, origin=(0.01, 0.0))
    assert not OUTER.covers(shifted)


def test_workspace_needs_a_non_empty_ring_around_the_inner_sector() -> None:
    with pytest.raises(ValueError, match="`outer` must contain `in_distribution`"):
        Workspace(in_distribution=OUTER, outer=INNER)
    with pytest.raises(ValueError, match="the extrapolation ring is empty"):
        Workspace(in_distribution=INNER, outer=INNER)


@settings(derandomize=True, max_examples=200)
@given(COORD, COORD, st.floats(min_value=-0.1, max_value=0.3, allow_nan=False))
def test_every_point_is_in_at_most_one_region(x: float, y: float, z: float) -> None:
    point = (x, y, z)
    memberships = [WS.contains(region, point) for region in REGIONS]
    assert sum(memberships) <= 1
    assert WS.region_of(point) == (REGIONS[memberships.index(True)] if any(memberships) else None)
    if OUTER.contains(point):
        assert WS.region_of(point) is not None


@settings(derandomize=True, max_examples=50)
@given(SEEDS, st.sampled_from(REGIONS))
def test_workspace_samples_land_in_the_requested_region(seed: int, region: str) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(10):
        assert WS.region_of(WS.sample(region, rng)) == region  # type: ignore[arg-type]


def test_unknown_regions_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown workspace region 'edge'"):
        WS.sample("edge", np.random.default_rng(0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown workspace region"):
        WS.contains("edge", (0.2, 0.0, 0.1))  # type: ignore[arg-type]


def test_reach_workspace_sits_in_front_of_the_arm_above_the_table() -> None:
    assert REACH_WORKSPACE.in_distribution == INNER
    assert REACH_WORKSPACE.outer == OUTER
    assert REACH_WORKSPACE.outer.height[0] > 0  # never inside the table top
    assert REGIONS == ("in_distribution", "extrapolation")
