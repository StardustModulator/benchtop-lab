# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace regions: sectors, the extrapolation ring and sampling."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_sim.regions import REGIONS, Sector, Workspace
from benchtop_sim.tasks import TASKS, make_task
from benchtop_sim.tasks._wall import WALL
from benchtop_sim.tasks.reach import REACH_WORKSPACE

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.task import ObjectPose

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


# ------------------------------------------------------------------------------- distance outside a region


def _dense_sector_points(sector: Sector) -> npt.NDArray[np.float64]:
    """A fine grid over the whole sector (boundaries included), for a brute-force nearest distance."""
    r = np.linspace(*sector.radius, 41)
    yaw = np.radians(np.linspace(*sector.yaw_deg, 181))
    z = np.linspace(*sector.height, 21)
    rr, yy, zz = np.meshgrid(r, yaw, z, indexing="ij")
    return np.stack(
        [sector.origin[0] + rr * np.cos(yy), sector.origin[1] + rr * np.sin(yy), zz], axis=-1
    ).reshape(-1, 3)


@settings(derandomize=True, max_examples=60, deadline=None)
@given(
    st.floats(-0.45, 0.45, allow_nan=False),
    st.floats(-0.45, 0.45, allow_nan=False),
    st.floats(-0.1, 0.3, allow_nan=False),
)
def test_sector_distance_matches_a_brute_force_nearest_point(x: float, y: float, z: float) -> None:
    grid = _dense_sector_points(INNER)
    brute = float(np.min(np.linalg.norm(grid - np.array([x, y, z]), axis=1)))
    exact = INNER.distance((x, y, z))
    assert exact <= brute + 1e-12  # the grid's points are in the sector, so never nearer than exact
    assert brute - exact < 0.004  # and the grid is fine enough to come within 4 mm of it
    assert (exact == 0.0) == INNER.contains((x, y, z))


EDGE = math.radians(35.0)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((0.22, 0.0, 0.08), 0.0),  # inside
        ((0.33, 0.0, 0.08), 0.05),  # beyond the outer radius
        ((0.10, 0.0, 0.08), 0.06),  # in the inner hole
        ((0.22, 0.0, 0.20), 0.06),  # above the height band
        ((0.31, 0.0, 0.19), math.hypot(0.03, 0.05)),  # beyond the radius and above: Pythagoras
        ((0.0, 0.0, 0.08), 0.16),  # on the axis: the inner radius in any direction
        # Behind the arm: the nearest point is the inner end of a yaw edge.
        (
            (-0.2, 0.0, 0.08),
            math.hypot(0.2 + 0.16 * math.cos(math.radians(35)), 0.16 * math.sin(math.radians(35))),
        ),
        ((0.22, 0.0), 0.0),  # a 2-D point ignores the height band
    ],
)
def test_sector_distance_examples(point: tuple[float, ...], expected: float) -> None:
    assert INNER.distance(point) == pytest.approx(expected, abs=1e-12)


def test_distance_to_a_yaw_edge_is_perpendicular_when_the_foot_lies_on_it() -> None:
    edge = math.radians(35)
    foot = 0.22 * np.array([math.cos(edge), math.sin(edge)])
    normal = np.array([-math.sin(edge), math.cos(edge)])
    assert INNER.distance((*(foot + 0.03 * normal), 0.08)) == pytest.approx(0.03, abs=1e-12)


@settings(derandomize=True, max_examples=40)
@given(SEEDS)
def test_distance_outside_is_zero_in_distribution_and_positive_in_the_ring(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(10):
        assert WS.distance_outside(WS.sample("in_distribution", rng)) == 0.0
        ring_point = WS.sample("extrapolation", rng)
        assert WS.distance_outside(ring_point) == INNER.distance(ring_point) > 0.0
        # The ring lies inside `outer`, so it is never farther out than outer's own extent allows.
        assert WS.distance_outside(ring_point) <= math.hypot(0.33 + 0.28, 0.18)


ANCHORS: dict[str, tuple[str, ...]] = {"obstacle_place": (WALL.name,)}
"""Tasks whose workspace places one anchor object and sets the others around it (the cube and goal ~6 cm
in front of and behind the wall); their own placement tests cover the rest."""


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_task_starts_extrapolation_episodes_in_the_ring_and_others_in_distribution(task: str) -> None:
    """In `extrapolation` something the task is about starts in the ring and nothing beyond `outer`."""
    definition = make_task(task)
    workspace: Workspace = definition.workspace  # type: ignore[attr-defined]
    flat = workspace.outer.height[0] == workspace.outer.height[1]  # objects on the table: compare (x, y)

    def placed(objects: Mapping[str, ObjectPose]) -> list[npt.NDArray[np.float64]]:
        """The positions the workspace governs, as the points it compares ((x, y) for a flat sector)."""
        names = ANCHORS.get(task, tuple(objects))
        return [np.asarray(objects[name].pos)[: 2 if flat else 3] for name in names]

    rng = np.random.default_rng(0)
    farthest = 0.0
    for _ in range(40):
        ring = placed(definition.sample_init(rng, "extrapolation").objects)
        regions = [workspace.region_of(point) for point in ring]
        assert "extrapolation" in regions, (task, regions)
        assert None not in regions, (task, regions)
        farthest = max(farthest, *(workspace.distance_outside(point) for point in ring))
        inside = placed(definition.sample_init(rng, "in_distribution").objects)
        assert all(workspace.region_of(point) == "in_distribution" for point in inside), task
    assert farthest > 0.02  # metres: the ring reaches clearly beyond the demonstrations


@pytest.mark.parametrize("point", [(math.nan, 0.0, 0.1), (0.2, math.inf), (0.2, 0.0, -math.inf)])
def test_distance_refuses_non_finite_points(point: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        INNER.distance(point)


@pytest.mark.parametrize("yaw_deg", [(-180.0, -90.0), (90.0, 180.0), (-180.0, 180.0)])
@pytest.mark.parametrize("dy", [0.0, -0.0])
def test_the_minus_x_axis_lies_in_a_sector_that_reaches_either_180_degree_edge(
    yaw_deg: tuple[float, float], dy: float
) -> None:
    """Regression (S15 cross-review): `atan2` gives +180 or -180 on the -x axis by the sign of a zero `dy`."""
    sector = Sector(radius=(0.1, 0.2), yaw_deg=yaw_deg, height=(0.0, 0.1))
    point = (-0.15, dy, 0.05)
    assert sector.contains(point)
    assert sector.distance(point) == 0.0


@pytest.mark.parametrize("dy", [0.0, -0.0])
def test_the_minus_x_axis_is_outside_a_sector_facing_plus_x(dy: float) -> None:
    sector = Sector(radius=(0.1, 0.2), yaw_deg=(-30.0, 30.0), height=(0.0, 0.1))
    point = (-0.15, dy, 0.05)
    assert not sector.contains(point)
    assert sector.distance(point) > 0.1


@given(st.floats(-0.3, 0.3), st.floats(-0.3, 0.3), st.sampled_from([(-180.0, -60.0), (60.0, 180.0)]))
@settings(max_examples=200, deadline=None)
def test_distance_is_zero_exactly_where_a_planar_point_is_contained(
    x: float, y: float, yaw_deg: tuple[float, float]
) -> None:
    sector = Sector(radius=(0.1, 0.2), yaw_deg=yaw_deg, height=(0.0, 0.1))
    assert (sector.distance((x, y)) == 0.0) == sector.contains((x, y))
