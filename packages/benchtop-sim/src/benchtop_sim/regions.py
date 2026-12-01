# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace regions: where a task may put its targets and objects (PLAN §6.4).

Every task has two regions:

- `in_distribution`: the region demonstrations and training episodes come from.
- `extrapolation`: a ring around it, for coverage studies ("does the policy work just outside its data?").

A region is described in the arm's own terms: an annular sector around the arm's base (a range of
distances and a range of directions in the table plane) with a height band above the table top. The
extrapolation ring is a larger `outer` sector with the in-distribution sector cut out, so the two regions
never overlap.

Examples:
    >>> ws = Workspace(
    ...     in_distribution=Sector(radius=(0.16, 0.28), yaw_deg=(-35, 35), height=(0.04, 0.14)),
    ...     outer=Sector(radius=(0.12, 0.33), yaw_deg=(-55, 55), height=(0.03, 0.18)),
    ... )
    >>> ws.region_of((0.22, 0.0, 0.08))
    'in_distribution'
    >>> ws.region_of((0.31, 0.0, 0.08))
    'extrapolation'
    >>> ws.region_of((0.50, 0.0, 0.08)) is None
    True
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = ["REGIONS", "Region", "Sector", "Workspace"]

Region = Literal["in_distribution", "extrapolation"]
REGIONS: Final[tuple[Region, ...]] = ("in_distribution", "extrapolation")
"""Every workspace region, in a fixed order."""

_MAX_TRIES: Final[int] = 10_000


def _interval(owner: str, name: str, values: Sequence[float], *, allow_point: bool = False) -> None:
    if len(values) != 2 or not all(math.isfinite(v) for v in values):  # noqa: PLR2004
        raise ValueError(f"{owner}: `{name}` must be two finite numbers (low, high), got {values!r}.")
    low, high = values
    if high < low or (high == low and not allow_point):
        raise ValueError(f"{owner}: `{name}` must satisfy low < high, got {values!r}.")


@dataclass(frozen=True, slots=True)
class Sector:
    """An annular sector around a vertical axis through `origin`, with a height band.

    Attributes:
        radius: `(min, max)` horizontal distance from `origin`, metres.
        yaw_deg: `(min, max)` direction in the table plane, degrees counter-clockwise from the world `+x`
            axis (the arm faces `+x`), within `[-180, 180]`.
        height: `(min, max)` height above the table top (`z`), metres. Equal ends make a flat region, for
            objects that rest on the table.
        origin: `(x, y)` of the axis, normally the arm's base.
    """

    radius: tuple[float, float]
    yaw_deg: tuple[float, float]
    height: tuple[float, float]
    origin: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("radius", "yaw_deg", "height", "origin"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        _interval("Sector", "radius", self.radius)
        _interval("Sector", "yaw_deg", self.yaw_deg)
        _interval("Sector", "height", self.height, allow_point=True)
        origin: tuple[float, ...] = self.origin
        if len(origin) != 2 or not all(math.isfinite(v) for v in origin):  # noqa: PLR2004
            raise ValueError(f"Sector: `origin` must be two finite numbers (x, y), got {self.origin!r}.")
        if self.radius[0] < 0:
            raise ValueError(f"Sector: `radius` must not be negative, got {self.radius!r}.")
        if self.yaw_deg[0] < -180 or self.yaw_deg[1] > 180:  # noqa: PLR2004
            raise ValueError(f"Sector: `yaw_deg` must lie within [-180, 180], got {self.yaw_deg!r}.")

    def contains(self, point: npt.ArrayLike) -> bool:
        """Whether a point lies in the sector (boundaries included).

        Args:
            point: `(x, y)` or `(x, y, z)` in the world frame, metres. A 2-D point skips the height check.
        """
        p = np.asarray(point, dtype=np.float64)
        dx, dy = float(p[0]) - self.origin[0], float(p[1]) - self.origin[1]
        r = math.hypot(dx, dy)
        if not self.radius[0] <= r <= self.radius[1]:
            return False
        if r > 0.0 and not self._faces(dx, dy):
            return False
        if p.shape[0] > 2:  # noqa: PLR2004
            return self.height[0] <= float(p[2]) <= self.height[1]
        return True

    def _faces(self, dx: float, dy: float) -> bool:
        """Whether the direction `(dx, dy)` (not both zero) lies inside `yaw_deg`, boundaries included.

        `atan2` puts the `-x` axis at `+180` or `-180` by the sign of a zero `dy`; both are the same
        direction, so it lies inside a sector that reaches either.
        """
        yaw = math.degrees(math.atan2(dy, dx))
        low, high = self.yaw_deg
        if abs(yaw) == 180.0:  # noqa: PLR2004
            return low == -180.0 or high == 180.0  # noqa: PLR2004
        return low <= yaw <= high

    def distance(self, point: npt.ArrayLike) -> float:
        """Euclidean distance from a point to the nearest point of the sector (0 inside it).

        Exact: the sector is an annular sector in the table plane times a height band, so the distance is
        `hypot(planar distance, height distance)`, and the planar distance is the radial gap when the point's
        direction lies inside `yaw_deg`, else the distance to the nearer of the two straight edges.

        Args:
            point: `(x, y)` or `(x, y, z)` in the world frame, metres. A 2-D point ignores the height band.

        Returns:
            Metres; 0.0 for a point inside the sector (boundaries included).

        Raises:
            ValueError: If the point has a NaN or infinite coordinate.

        Examples:
            >>> s = Sector(radius=(0.1, 0.2), yaw_deg=(-30, 30), height=(0.0, 0.1))
            >>> round(s.distance((0.25, 0.0, 0.05)), 6), round(s.distance((0.15, 0.0, 0.13)), 6)
            (0.05, 0.03)
        """
        p = np.asarray(point, dtype=np.float64)
        if not np.all(np.isfinite(p)):
            raise ValueError(f"Sector.distance(): the point must be finite, got {point!r}.")
        dx, dy = float(p[0]) - self.origin[0], float(p[1]) - self.origin[1]
        r = math.hypot(dx, dy)
        r_lo, r_hi = self.radius
        if r > 0.0 and self._faces(dx, dy):
            planar = max(r_lo - r, r - r_hi, 0.0)
        elif r == 0.0:
            planar = r_lo
        else:
            planar = min(_segment_distance((dx, dy), yaw, r_lo, r_hi) for yaw in self.yaw_deg)
        vertical = 0.0
        if p.shape[0] > 2:  # noqa: PLR2004
            z = float(p[2])
            vertical = max(self.height[0] - z, z - self.height[1], 0.0)
        return math.hypot(planar, vertical)

    def covers(self, other: Sector) -> bool:
        """Whether `other` lies entirely inside this sector (same origin, every range nested)."""
        return self.origin == other.origin and all(
            mine[0] <= theirs[0] and theirs[1] <= mine[1]
            for mine, theirs in (
                (self.radius, other.radius),
                (self.yaw_deg, other.yaw_deg),
                (self.height, other.height),
            )
        )

    def sample(self, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw a point uniformly over the sector's area (and uniformly in height).

        Args:
            rng: The generator to draw from (e.g. the episode's `objects` stream).

        Returns:
            `(x, y, z)` in the world frame, metres.
        """
        r_lo, r_hi = self.radius
        r = math.sqrt(rng.uniform(r_lo * r_lo, r_hi * r_hi))  # uniform in area, not in radius
        yaw = math.radians(rng.uniform(*self.yaw_deg))
        z = rng.uniform(*self.height) if self.height[1] > self.height[0] else self.height[0]
        return np.array(
            [self.origin[0] + r * math.cos(yaw), self.origin[1] + r * math.sin(yaw), z], dtype=np.float64
        )


@dataclass(frozen=True, slots=True)
class Workspace:
    """A task's two regions: `in_distribution`, and the `extrapolation` ring around it.

    Attributes:
        in_distribution: The demonstration region.
        outer: The outer boundary of the extrapolation ring; must contain `in_distribution` and be larger.
            The ring is `outer` minus `in_distribution`.

    Raises:
        ValueError: If `outer` does not contain `in_distribution`, or equals it (an empty ring).
    """

    in_distribution: Sector
    outer: Sector

    def __post_init__(self) -> None:
        if not self.outer.covers(self.in_distribution):
            raise ValueError(
                "Workspace: `outer` must contain `in_distribution` (same origin, every range nested), got "
                f"outer={self.outer!r}, in_distribution={self.in_distribution!r}."
            )
        if self.outer == self.in_distribution:
            raise ValueError(
                "Workspace: `outer` equals `in_distribution`, so the extrapolation ring is empty."
            )

    def region_of(self, point: npt.ArrayLike) -> Region | None:
        """Which region a point is in, or `None` outside both."""
        if self.in_distribution.contains(point):
            return "in_distribution"
        if self.outer.contains(point):
            return "extrapolation"
        return None

    def distance_outside(self, point: npt.ArrayLike) -> float:
        """How far a point lies outside the `in_distribution` region, in metres (0 inside it).

        Coverage studies bin `extrapolation` episodes by this distance ("how far beyond the demonstrations
        did the policy still succeed?"); see `Sector.distance` for the exact definition.

        Args:
            point: `(x, y)` or `(x, y, z)` in the world frame, metres.

        Returns:
            Metres; 0.0 inside the in-distribution region.
        """
        return self.in_distribution.distance(point)

    def contains(self, region: Region, point: npt.ArrayLike) -> bool:
        """Whether a point lies in `region`."""
        _check_region(region)
        return self.region_of(point) == region

    def sample(self, region: Region, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw a point uniformly over a region (the ring by rejection from `outer`).

        Args:
            region: `"in_distribution"` or `"extrapolation"`.
            rng: The generator to draw from.

        Returns:
            `(x, y, z)` in the world frame, metres.

        Raises:
            ValueError: If the region is unknown.
            RuntimeError: If the ring is too thin to hit by rejection (a degenerate workspace).
        """
        _check_region(region)
        if region == "in_distribution":
            return self.in_distribution.sample(rng)
        for _ in range(_MAX_TRIES):
            point = self.outer.sample(rng)
            if not self.in_distribution.contains(point):
                return point
        raise RuntimeError(  # pragma: no cover - only a ring that is a vanishing fraction of `outer`
            "Workspace.sample(): no point of the extrapolation ring found; widen `outer`."
        )


def _segment_distance(point: tuple[float, float], yaw_deg: float, r_lo: float, r_hi: float) -> float:
    """Distance from `point` (relative to the axis) to the edge from `r_lo` to `r_hi` along `yaw_deg`."""
    ux, uy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    along = min(max(point[0] * ux + point[1] * uy, r_lo), r_hi)
    return math.hypot(point[0] - along * ux, point[1] - along * uy)


def _check_region(region: object) -> None:
    if region not in REGIONS:
        raise ValueError(f"Unknown workspace region {region!r}; use one of {list(REGIONS)}.")
