# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Coverage grids count the right cells, weigh sector cells by their area, and test sparseness exactly."""

import math

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from benchtop_data.coverage import Part, Rectangle, Sector, binomial_cdf, grid_coverage


def test_rectangle_counts_by_cell() -> None:
    area = Rectangle(x=(0.0, 0.3), y=(-0.3, 0.3))
    points = np.array([[0.01, -0.29], [0.11, 0.0], [0.12, 0.05], [0.29, 0.29], [0.3, 0.3], [0.0, -0.3]])
    grid = grid_coverage(points, area, rows=3, cols=2)
    assert grid.counts.tolist() == [[2, 0], [0, 2], [0, 2]]
    assert (grid.rows, grid.cols, grid.cells, grid.inside, grid.occupied) == (3, 2, 6, 6, 3)
    assert grid.outside == ()
    assert grid.shares.tolist() == [[1 / 6] * 2] * 3


def test_points_on_the_far_edge_count_in_the_last_cell() -> None:
    grid = grid_coverage(np.array([[1.0, 1.0]]), Rectangle(x=(0.0, 1.0), y=(0.0, 1.0)), rows=4, cols=4)
    assert grid.counts[3, 3] == 1


def test_points_outside_beyond_the_margin_are_not_counted() -> None:
    area = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))
    points = np.array([[0.305, 0.1], [0.32, 0.1], [0.05, -0.005], [-0.5, 0.0]])
    grid = grid_coverage(points, area, rows=3, cols=3, margin=0.01)
    assert grid.outside == (1, 3)
    assert grid.counts[2, 1] == 1  # 5 mm past the far edge: measurement error, the nearest cell
    assert grid.counts[0, 0] == 1
    assert grid.inside == 2


def test_sector_cells_by_radius_and_direction() -> None:
    area = Sector(radius=(0.1, 0.4), yaw_deg=(-90.0, 90.0))
    polar = [(0.15, -80.0), (0.15, 0.0), (0.25, 10.0), (0.35, 85.0), (0.35, 89.0), (0.39, -1.0)]
    points = np.array([[r * math.cos(math.radians(a)), r * math.sin(math.radians(a))] for r, a in polar])
    grid = grid_coverage(points, area, rows=3, cols=3)
    assert grid.counts.tolist() == [[1, 1, 0], [0, 1, 0], [0, 1, 2]]


def test_sector_with_an_origin() -> None:
    area = Sector(radius=(0.0, 1.0), yaw_deg=(0.0, 90.0), origin=(5.0, 5.0))
    grid = grid_coverage(np.array([[5.1, 5.1], [4.9, 5.1]]), area, rows=1, cols=2)
    assert grid.counts.tolist() == [[0, 1]]
    assert grid.outside == (1,)


def test_sector_shares_follow_area() -> None:
    area = Sector(radius=(0.0, 0.3), yaw_deg=(-45.0, 45.0))
    shares = area.shares(3, 2)
    assert shares.sum() == pytest.approx(1.0)
    assert shares[:, 0].tolist() == pytest.approx([1 / 18, 3 / 18, 5 / 18])  # rings of 1, 3 and 5 units
    assert np.array_equal(shares[:, 0], shares[:, 1])


def test_a_point_on_the_minus_x_axis_belongs_to_a_band_from_minus_180() -> None:
    area = Sector(radius=(0.1, 0.3), yaw_deg=(-180.0, -90.0))
    grid = grid_coverage(np.array([[-0.2, 0.0]]), area, rows=1, cols=3)
    assert grid.counts.tolist() == [[1, 0, 0]]
    assert grid.outside == ()


def test_a_sector_margin_is_metres_along_the_arc() -> None:
    area = Sector(radius=(0.1, 0.3), yaw_deg=(0.0, 90.0))
    just_past = 0.2 * math.radians(-1.0)  # 1° past the edge at 0.2 m is 3.5 mm along the arc
    grid = grid_coverage(np.array([[0.2, just_past]]), area, rows=1, cols=1, margin=0.005)
    assert grid.outside == ()
    grid = grid_coverage(np.array([[0.2, just_past]]), area, rows=1, cols=1, margin=0.002)
    assert grid.outside == (0,)


def test_expected_counts_and_occupancy() -> None:
    grid = grid_coverage(np.full((10, 2), 0.05), Rectangle(x=(0.0, 1.0), y=(0.0, 1.0)), rows=2, cols=5)
    assert grid.expected().tolist() == [[1.0] * 5] * 2
    assert grid.occupied == 1


@pytest.mark.parametrize(("count", "trials", "p"), [(0, 10, 0.5), (3, 20, 0.1), (0, 40, 1 / 9), (5, 60, 0.3)])
def test_binomial_cdf_matches_the_definition(count: int, trials: int, p: float) -> None:
    exact = sum(math.comb(trials, k) * p**k * (1 - p) ** (trials - k) for k in range(count + 1))
    assert binomial_cdf(count, trials, p) == pytest.approx(exact, rel=1e-9)


def test_binomial_cdf_edges() -> None:
    assert binomial_cdf(5, 5, 0.3) == 1.0
    assert binomial_cdf(0, 5, 0.0) == 1.0
    assert binomial_cdf(2, 5, 1.0) == 0.0
    assert 0.0 < binomial_cdf(0, 5000, 0.01) < 1e-20  # no underflow to a wrong 0 or overflow


def _no_third_column(n: int, seed: int = 0) -> npt.NDArray[np.float64]:
    points = np.random.default_rng(seed).uniform(0.0, 0.3, (n, 2))
    points[:, 1] = np.where(
        points[:, 1] > 0.2, points[:, 1] - 0.1, points[:, 1]
    )  # nothing in the third column
    return points


def test_an_empty_column_is_reported_as_one_part() -> None:
    area = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))
    grid = grid_coverage(_no_third_column(20), area, rows=3, cols=3)
    assert grid.counts[:, 2].tolist() == [0, 0, 0]
    # the column: (2/3)^20 ≈ 0.0003 is below 0.01 / 15 parts; its cells are not listed again
    assert grid.under_covered(0.01) == [Part(None, 2)]
    assert Part(None, 2).kind == "column"
    assert grid.count(Part(None, 2)) == 0
    assert grid.share(Part(None, 2)) == pytest.approx(1 / 3)


def test_too_few_starts_prove_nothing() -> None:
    area = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))
    grid = grid_coverage(_no_third_column(12), area, rows=3, cols=3)
    assert grid.under_covered(0.01) == []  # (2/3)^12 ≈ 0.008: could be chance


@pytest.mark.parametrize(("n", "flagged"), [(40, False), (70, True)])
def test_a_single_empty_cell_needs_many_starts(n: int, flagged: bool) -> None:
    area = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))
    points = np.random.default_rng(1).uniform(0.0, 0.3, (n, 2))
    corner = (points[:, 0] > 0.2) & (points[:, 1] > 0.2)
    points[corner] -= 0.1  # moved into the middle cell
    grid = grid_coverage(points, area, rows=3, cols=3)
    assert grid.counts[2, 2] == 0
    assert (grid.under_covered(0.01) == [Part(2, 2)]) is flagged  # (8/9)^n below 0.01 / 15?


def test_a_sparse_part_is_found_too() -> None:
    area = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))
    points = _no_third_column(60, seed=2)
    points[:2, 1] = 0.25  # two starts in the third column, where an even spread puts 20
    grid = grid_coverage(points, area, rows=3, cols=3)
    assert grid.count(Part(None, 2)) == 2
    assert grid.under_covered(0.01) == [Part(None, 2)]


def test_parts_of_a_grid() -> None:
    one_row = grid_coverage(np.zeros((1, 2)), Rectangle(x=(-1.0, 1.0), y=(-1.0, 1.0)), rows=1, cols=3)
    assert one_row.parts() == [Part(0, 0), Part(0, 1), Part(0, 2)]  # its columns are its cells
    square = grid_coverage(np.zeros((1, 2)), Rectangle(x=(-1.0, 1.0), y=(-1.0, 1.0)), rows=2, cols=2)
    assert [p.kind for p in square.parts()] == ["row", "row", "column", "column"] + ["cell"] * 4


def test_areas_reject_backwards_ranges_and_bad_directions() -> None:
    with pytest.raises(ValidationError, match="min < max"):
        Rectangle(x=(0.3, 0.0), y=(0.0, 1.0))
    with pytest.raises(ValidationError, match="must not be negative"):
        Sector(radius=(-0.1, 0.2), yaw_deg=(0.0, 10.0))
    with pytest.raises(ValidationError, match=r"within \[-360, 360\]"):
        Sector(radius=(0.1, 0.2), yaw_deg=(0.0, 370.0))
    with pytest.raises(ValidationError, match="at most 360 degrees"):
        Sector(radius=(0.1, 0.2), yaw_deg=(-180.0, 270.0))


def test_descriptions_are_readable() -> None:
    assert (
        Rectangle(x=(0.0, 0.3), y=(-0.15, 0.15)).describe()
        == "x 0\N{EN DASH}0.3\N{NO-BREAK SPACE}m, y \N{MINUS SIGN}0.15 to 0.15\N{NO-BREAK SPACE}m"
    )
    sector = Sector(radius=(0.17, 0.27), yaw_deg=(-45.0, 45.0))
    assert sector.describe() == "radius 0.17\N{EN DASH}0.27\N{NO-BREAK SPACE}m, yaw \N{MINUS SIGN}45 to 45°"
    assert (
        sector.part(Part(0, 2), 2, 3) == "radius 0.17\N{EN DASH}0.22\N{NO-BREAK SPACE}m, yaw 15\N{EN DASH}45°"
    )
    assert sector.part(Part(None, 0), 2, 3) == "yaw \N{MINUS SIGN}45 to \N{MINUS SIGN}15°"
    rectangle = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))
    assert rectangle.part(Part(1, None), 3, 3) == "x 0.1\N{EN DASH}0.2\N{NO-BREAK SPACE}m"


@pytest.mark.parametrize(("n", "flagged"), [(18, False), (19, True)])
def test_a_missing_third_is_found_from_19_starts(n: int, flagged: bool) -> None:
    """Pins the documented figure: (2/3)^18 = 0.00068 is not below 0.01 / 15 = 0.00067; (2/3)^19 is."""
    points = np.column_stack([np.linspace(0.11, 0.29, n), np.linspace(0.01, 0.29, n)])  # no x below 0.1
    grid = grid_coverage(points, Rectangle(x=(0.0, 0.3), y=(0.0, 0.3)), rows=3, cols=3)
    assert grid.count(Part(0, None)) == 0
    assert (Part(0, None) in grid.under_covered(0.01)) is flagged


@pytest.mark.parametrize(("n", "flagged"), [(62, False), (63, True)])
def test_a_single_empty_cell_is_found_from_63_starts(n: int, flagged: bool) -> None:
    """(8/9)^62 = 0.00067 is not below 0.01 / 15; (8/9)^63 is."""
    cells = [(r, c) for r in range(3) for c in range(3) if (r, c) != (2, 2)]
    centres = np.array([[0.05 + 0.1 * cells[i % 8][0], 0.05 + 0.1 * cells[i % 8][1]] for i in range(n)])
    grid = grid_coverage(centres, Rectangle(x=(0.0, 0.3), y=(0.0, 0.3)), rows=3, cols=3)
    assert grid.counts[2, 2] == 0
    assert (grid.under_covered(0.01) == [Part(2, 2)]) is flagged


def test_a_band_across_the_minus_x_axis() -> None:
    area = Sector(radius=(0.1, 0.3), yaw_deg=(150.0, 210.0))
    polar = [(0.2, 160.0), (0.2, 179.0), (0.2, -179.0), (0.2, -160.0), (0.2, 0.0)]
    points = np.array([[r * math.cos(math.radians(a)), r * math.sin(math.radians(a))] for r, a in polar])
    grid = grid_coverage(points, area, rows=1, cols=2)
    assert grid.counts.tolist() == [[2, 2]]
    assert grid.outside == (4,)


def test_a_point_just_past_the_plus_180_edge_is_within_the_margin() -> None:
    """Review S33: yaw −179.5° is 0.5° past a band ending at 180°, not 270° away from it."""
    area = Sector(radius=(0.1, 0.3), yaw_deg=(90.0, 180.0))
    angle = math.radians(-179.5)
    point = np.array([[0.2 * math.cos(angle), 0.2 * math.sin(angle)]])
    assert grid_coverage(point, area, rows=1, cols=1, margin=0.01).outside == ()
    assert grid_coverage(point, area, rows=1, cols=1, margin=0.001).outside == (0,)
