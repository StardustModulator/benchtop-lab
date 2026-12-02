# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Where objects start, on a grid over the area they should cover (D11).

An area is a `Rectangle` (`x` and `y` ranges, in metres) or a `Sector` (a band of radii and directions around
an origin, the shape of Benchtop's simulated workspaces: `radius` in metres, `yaw_deg` counter-clockwise from
the `+x` axis). A grid of `rows × cols` cells splits the first coordinate (`x`, or the radius) into rows and
the second (`y`, or the direction) into columns:

```pycon
>>> import numpy as np
>>> area = Rectangle(x=(0.0, 0.3), y=(-0.15, 0.15))
>>> grid = grid_coverage(np.array([[0.05, -0.1], [0.06, -0.12], [0.25, 0.1]]), area, rows=3, cols=3)
>>> grid.counts.tolist()
[[2, 0, 0], [0, 0, 0], [0, 0, 1]]
>>> grid.occupied, grid.cells
(2, 9)

```

If the starts were spread evenly over the area, each cell would hold a share of them proportional to its area.
A cell holding improbably few, given that share (an exact binomial test, corrected for the number of cells),
is *under-covered*: a part of the workspace the demonstrations rarely or never show.
"""

import math
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from benchtop_core.schema import StrictModel

__all__ = [
    "CoverageArea",
    "GridCoverage",
    "Part",
    "Rectangle",
    "Sector",
    "binomial_cdf",
    "grid_coverage",
]

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]
type BoolArray = npt.NDArray[np.bool_]

_HALF_TURN: Final = 180.0
_M: Final = "\u00a0m"


def _increasing(name: str, bounds: tuple[float, float]) -> None:
    if not bounds[0] < bounds[1]:
        msg = f"`{name}` must be (min, max) with min < max, got {list(bounds)}"
        raise ValueError(msg)


def _metres(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return ("0" if text in {"-0", ""} else text).replace("-", "\N{MINUS SIGN}")


def _range(low: float, high: float, unit: str) -> str:
    joiner = " to " if low < 0 or high < 0 else "\N{EN DASH}"
    return f"{_metres(low)}{joiner}{_metres(high)}{unit}"


class Rectangle(StrictModel):
    """A rectangle on the table, in metres.

    Attributes:
        kind: Always `rectangle`.
        x: `(min, max)` of the first coordinate; the grid's rows split it.
        y: `(min, max)` of the second coordinate; the grid's columns split it.
    """

    kind: Literal["rectangle"] = "rectangle"
    x: tuple[float, float]
    y: tuple[float, float]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _increasing("x", self.x)
        _increasing("y", self.y)
        return self

    def describe(self) -> str:
        """`x 0–0.3 m, y −0.15 to 0.15 m`."""
        return f"x {_range(*self.x, _M)}, y {_range(*self.y, _M)}"

    def coordinates(self, points: FloatArray) -> FloatArray:
        """The points' `(x, y)`, unchanged (the grid's two coordinates)."""
        return points

    def bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The ranges the rows and the columns split."""
        return self.x, self.y

    def margins(self, points: FloatArray, margin: float) -> FloatArray:
        """How far each coordinate may lie outside its range and still count as inside (metres)."""
        return np.full(points.shape, margin)

    def shares(self, rows: int, cols: int) -> FloatArray:
        """Each cell's share of the area (all equal)."""
        return np.full((rows, cols), 1.0 / (rows * cols))

    def part(self, part: "Part", rows: int, cols: int) -> str:
        """A readable description of a cell, a row or a column of a `rows × cols` grid."""
        xs = np.linspace(*self.x, rows + 1)
        ys = np.linspace(*self.y, cols + 1)
        words = []
        if part.row is not None:
            words.append(f"x {_range(xs[part.row], xs[part.row + 1], _M)}")
        if part.col is not None:
            words.append(f"y {_range(ys[part.col], ys[part.col + 1], _M)}")
        return ", ".join(words)


class Sector(StrictModel):
    """A band of radii and directions around an origin, like the workspaces of Benchtop's simulated tasks.

    Attributes:
        kind: Always `sector`.
        radius: `(min, max)` distance from `origin` in the table plane, metres; the grid's rows split it.
        yaw_deg: `(min, max)` direction, degrees counter-clockwise from the `+x` axis, within `[-360, 360]`
            and at most a full turn apart (`(150, 210)` is the band either side of `-x`); the grid's columns
            split it.
        origin: `(x, y)` of the centre, normally the arm's base.
    """

    kind: Literal["sector"] = "sector"
    radius: tuple[float, float]
    yaw_deg: tuple[float, float]
    origin: tuple[float, float] = (0.0, 0.0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _increasing("radius", self.radius)
        _increasing("yaw_deg", self.yaw_deg)
        if self.radius[0] < 0:
            msg = f"`radius` must not be negative, got {list(self.radius)}"
            raise ValueError(msg)
        if self.yaw_deg[0] < -2 * _HALF_TURN or self.yaw_deg[1] > 2 * _HALF_TURN:
            msg = f"`yaw_deg` must lie within [-360, 360], got {list(self.yaw_deg)}"
            raise ValueError(msg)
        if self.yaw_deg[1] - self.yaw_deg[0] > 2 * _HALF_TURN:
            msg = f"`yaw_deg` must span at most 360 degrees, got {list(self.yaw_deg)}"
            raise ValueError(msg)
        return self

    def describe(self) -> str:
        """`radius 0.17–0.27 m, yaw −45 to 45°`."""
        return f"radius {_range(*self.radius, _M)}, yaw {_range(*self.yaw_deg, '°')}"

    def coordinates(self, points: FloatArray) -> FloatArray:
        """Each point's `(radius, yaw in degrees)` around the origin."""
        dx = points[:, 0] - self.origin[0]
        dy = points[:, 1] - self.origin[1]
        # directions are measured from the band's centre and wrapped into the half-turn either side of it, so
        # a band may cross the -x axis (150 to 210) and a point just past either edge stays just past it
        centre = (self.yaw_deg[0] + self.yaw_deg[1]) / 2
        offset = np.degrees(np.arctan2(dy, dx)) - centre
        yaw = centre + (offset + _HALF_TURN) % (2 * _HALF_TURN) - _HALF_TURN
        return np.stack([np.hypot(dx, dy), yaw], axis=1)

    def bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The ranges the rows and the columns split."""
        return self.radius, self.yaw_deg

    def margins(self, points: FloatArray, margin: float) -> FloatArray:
        """The tolerance in metres on the radius and, at each point's radius, in degrees on the direction."""
        radius = np.maximum(self.coordinates(points)[:, 0], 1e-9)
        return np.stack([np.full(len(points), margin), np.degrees(margin / radius)], axis=1)

    def shares(self, rows: int, cols: int) -> FloatArray:
        """Each cell's share of the area: outer rings are larger."""
        edges = np.linspace(*self.radius, rows + 1) ** 2
        rings = np.diff(edges) / (edges[-1] - edges[0])
        return np.repeat(rings[:, None] / cols, cols, axis=1)

    def part(self, part: "Part", rows: int, cols: int) -> str:
        """A readable description of a cell, a row (a ring) or a column (a wedge) of a `rows × cols` grid."""
        radii = np.linspace(*self.radius, rows + 1)
        yaws = np.linspace(*self.yaw_deg, cols + 1)
        words = []
        if part.row is not None:
            words.append(f"radius {_range(radii[part.row], radii[part.row + 1], _M)}")
        if part.col is not None:
            words.append(f"yaw {_range(round(yaws[part.col], 1), round(yaws[part.col + 1], 1), '°')}")
        return ", ".join(words)


type CoverageArea = Annotated[Rectangle | Sector, Field(discriminator="kind")]
"""The area start positions should cover: a `Rectangle` or a `Sector`."""


def binomial_cdf(count: int, trials: int, probability: float) -> float:
    """`P(X ≤ count)` for `X ~ Binomial(trials, probability)`, computed exactly in log space.

    Example:
        >>> round(binomial_cdf(0, 10, 0.5), 6)
        0.000977
    """
    if count >= trials or probability <= 0.0:
        return 1.0
    if probability >= 1.0:
        return 0.0
    log_p, log_q = math.log(probability), math.log1p(-probability)
    terms = [
        math.lgamma(trials + 1)
        - math.lgamma(k + 1)
        - math.lgamma(trials - k + 1)
        + k * log_p
        + (trials - k) * log_q
        for k in range(count + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * math.fsum(math.exp(term - top) for term in terms))


@dataclass(frozen=True, slots=True)
class Part:
    """A part of a grid: one cell, a whole row (`col` is `None`) or a whole column (`row` is `None`).

    Attributes:
        row: The row, or `None` for a whole column.
        col: The column, or `None` for a whole row.
    """

    row: int | None
    col: int | None

    @property
    def kind(self) -> Literal["cell", "row", "column"]:
        """`cell`, `row` or `column`."""
        if self.row is None:
            return "column"
        return "row" if self.col is None else "cell"


@dataclass(frozen=True, slots=True)
class GridCoverage:
    """How many start positions fall in each cell of a grid over an area.

    Attributes:
        area: The area.
        counts: `(rows, cols)` number of positions in each cell.
        shares: `(rows, cols)` each cell's share of the area.
        outside: Positions (indices into the points given) outside the area by more than the margin; they are
            not counted in any cell.
    """

    area: Rectangle | Sector
    counts: IntArray
    shares: FloatArray
    outside: tuple[int, ...]

    @property
    def rows(self) -> int:
        """Number of rows."""
        return int(self.counts.shape[0])

    @property
    def cols(self) -> int:
        """Number of columns."""
        return int(self.counts.shape[1])

    @property
    def cells(self) -> int:
        """Number of cells."""
        return int(self.counts.size)

    @property
    def inside(self) -> int:
        """Number of positions counted in a cell."""
        return int(self.counts.sum())

    @property
    def occupied(self) -> int:
        """Number of cells holding at least one position."""
        return int((self.counts > 0).sum())

    def expected(self) -> FloatArray:
        """How many positions each cell would hold on average if they were spread evenly over the area."""
        expected: FloatArray = self.shares * self.inside
        return expected

    def parts(self) -> list[Part]:
        """Every row and column (if the grid has several of each; else they are cells), then every cell."""
        strips = []
        if self.rows > 1 and self.cols > 1:
            strips = [Part(row, None) for row in range(self.rows)] + [
                Part(None, col) for col in range(self.cols)
            ]
        return strips + [Part(row, col) for row in range(self.rows) for col in range(self.cols)]

    def count(self, part: Part) -> int:
        """Number of positions in a part."""
        return int(self.counts[self._index(part)].sum())

    def share(self, part: Part) -> float:
        """A part's share of the area."""
        return float(self.shares[self._index(part)].sum())

    def _index(self, part: Part) -> tuple[slice | int, slice | int]:
        return (
            slice(None) if part.row is None else part.row,
            slice(None) if part.col is None else part.col,
        )

    def under_covered(self, significance: float) -> list[Part]:
        """Rows, columns and cells holding improbably few positions for an even spread.

        A part is under-covered when, for positions spread evenly over the area, holding as few as it does
        has probability below `significance / parts` (Bonferroni's correction over every row, column and cell
        tested, so that across the whole grid the chance of a false alarm stays below `significance`).
        Testing whole rows and columns finds a side of the workspace left out with fewer episodes than
        testing cells alone would need. Cells inside an under-covered row or column are not repeated.

        Args:
            significance: The false-alarm probability for the whole grid.

        Returns:
            The under-covered rows and columns, then cells, in row-major order.
        """
        parts = self.parts()
        limit = significance / len(parts)
        found = [p for p in parts if binomial_cdf(self.count(p), self.inside, self.share(p)) < limit]
        strips = [p for p in found if p.kind != "cell"]
        return strips + [
            p for p in found if p.kind == "cell" and not any(s.row == p.row or s.col == p.col for s in strips)
        ]


def grid_coverage(
    points: FloatArray, area: Rectangle | Sector, *, rows: int, cols: int, margin: float = 0.0
) -> GridCoverage:
    """Count positions per cell of a `rows × cols` grid over an area.

    Args:
        points: `(n, 2)` positions `(x, y)` in metres, in the area's frame.
        area: The area.
        rows: Cells along the first coordinate (`x`, or the radius).
        cols: Cells along the second coordinate (`y`, or the direction).
        margin: Positions up to this many metres outside the area count in the nearest edge cell
            (measurement error); further out they are `outside`.

    Returns:
        The counts.
    """
    coords = area.coordinates(np.asarray(points, np.float64).reshape(-1, 2))
    tolerance = area.margins(np.asarray(points, np.float64).reshape(-1, 2), margin)
    (low0, high0), (low1, high1) = area.bounds()
    low = np.array([low0, low1])
    high = np.array([high0, high1])
    within: BoolArray = np.all((coords >= low - tolerance) & (coords <= high + tolerance), axis=1)
    counts = np.zeros((rows, cols), dtype=np.int64)
    if within.any():
        scaled = (coords[within] - low) / (high - low)
        row = np.clip(np.floor(scaled[:, 0] * rows), 0, rows - 1).astype(np.int64)
        col = np.clip(np.floor(scaled[:, 1] * cols), 0, cols - 1).astype(np.int64)
        np.add.at(counts, (row, col), 1)
    return GridCoverage(
        area=area,
        counts=counts,
        shares=area.shares(rows, cols),
        outside=tuple(int(i) for i in np.flatnonzero(~within)),
    )
