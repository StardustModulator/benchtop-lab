# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Which way around a wall a path went: `left`, `right` or `none` (the `route` of `obstacle_place`).

**The wall's frame** (`WallFrame`). `u` runs across the wall, from the side where the path starts (the
*near* side, `u <= 0`) to the *far* side (`u > 0`); `v` runs along the wall, with `+v` on the left of a
traveller crossing from near to far. For `obstacle_place`, whose wall stands across the line from the arm
to the goal, `+v` is the arm's left in the wall's own frame: it is the world `+y` only for an unturned wall on
the `+x` axis, and turns with the wall otherwise. The wall spans `|v| <= half_length` at `u = 0`.

**Route** (`RouteTracker`, `classify_route`). The path is a sequence of points, one per control step (the
object's centre). Each time a step crosses the line `u = 0` from the near side to the far side, the point
where it crossed (linearly interpolated between the two steps) decides the route: more than `margin` beyond
the left end (`v > half_length + margin`) is `left`, more than `margin` beyond the right end is `right`, and
anywhere else (along the wall, over its top or through it, or so close past an end that the object must
have overlapped the wall) is `none`. The margin is how far the object reaches from its centre in the
travel plane at any heading, so a crossing beyond it cannot have overlapped the wall; `obstacle_place` uses
its cube's half-diagonal, about 2.1 cm for the 3 cm cube.
Crossing back to the near side resets the route to `none`. So the route always describes how the path
reached the side it is on now: `none` on the near side, or on the far side reached over or through the wall;
`left` or `right` once it went around an end and stayed. Only the latest crossing counts: a path that goes
around the left end, comes back around the right end and goes around the right end again took the `right`
route.

**As a metric** (`ROUTE_CODES`). Environment metrics are numbers, so the route is reported as `+1.0`
(`left`), `−1.0` (`right`) or `0.0` (`none`), the sign of the side; `route_name` turns a code back into its
name. It is a category, not a quantity: convert it with `route_name` rather than averaging it.

Examples:
    >>> classify_route([(-0.05, 0.0), (-0.05, 0.1), (0.05, 0.1), (0.05, 0.0)], half_length=0.06)
    'left'
    >>> classify_route([(-0.05, 0.0), (0.05, 0.0)], half_length=0.06)
    'none'
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

__all__ = ["ROUTES", "ROUTE_CODES", "Route", "RouteTracker", "WallFrame", "classify_route", "route_name"]

type Route = Literal["left", "right", "none"]

ROUTES: Final[tuple[Route, ...]] = ("left", "right", "none")
"""Every route, in the order the docs list them."""

ROUTE_CODES: Final[Mapping[Route, float]] = MappingProxyType({"left": 1.0, "right": -1.0, "none": 0.0})
"""The number each route is reported as in `info["metrics"]["route"]`."""


def route_name(code: float) -> Route:
    """The route a metric code stands for (see `ROUTE_CODES`).

    Raises:
        ValueError: If `code` is not one of the codes.

    Examples:
        >>> route_name(-1.0)
        'right'
    """
    for name, value in ROUTE_CODES.items():
        if code == value:
            return name
    raise ValueError(
        f"route_name: {code!r} is not a route code; expected one of {dict(ROUTE_CODES)} "
        "(the `route` metric of `obstacle_place`)."
    )


def _positive(name: str, value: float) -> float:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"`{name}` must be a positive number of metres, got {value!r}.")
    return float(value)


@dataclass(frozen=True, slots=True)
class WallFrame:
    """A wall's frame in the table plane (see the module docstring).

    Attributes:
        centre: `(x, y)` of the wall's centre, metres.
        yaw: Direction of `+u` (across the wall, toward the far side), radians from the world `+x` axis.
        half_length: Half the wall's length along `v`, metres.

    Raises:
        ValueError: If `half_length` is not positive or `yaw` is not finite.

    Examples:
        >>> frame = WallFrame(centre=(0.2, 0.0), yaw=0.0, half_length=0.06)
        >>> frame.to_local([0.25, 0.1, 0.0]).round(3).tolist()
        [[0.05, 0.1]]
    """

    centre: tuple[float, float]
    yaw: float
    half_length: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "half_length", _positive("WallFrame.half_length", self.half_length))
        if not math.isfinite(self.yaw):
            raise ValueError(f"WallFrame: `yaw` must be a finite angle in radians, got {self.yaw!r}.")

    def to_local(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """World points (shape `(n, 2)`, `(n, 3)`, `(2,)` or `(3,)`; `z` is ignored) as `(u, v)` rows."""
        world = np.atleast_2d(np.asarray(points, dtype=np.float64))[:, :2] - np.asarray(self.centre)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.column_stack((world[:, 0] * c + world[:, 1] * s, -world[:, 0] * s + world[:, 1] * c))

    def to_world(self, u: float, v: float, z: float = 0.0) -> npt.NDArray[np.float64]:
        """The world point `(x, y, z)` at wall coordinates `(u, v)` and height `z`."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.centre[0] + u * c - v * s, self.centre[1] + u * s + v * c, z])


class RouteTracker:
    """Follows a path one point per step and reports its route (see the module docstring).

    Args:
        half_length: Half the wall's length, metres.
        margin: How far beyond an end of the wall a crossing must be to count as going around it, metres
            (zero or more; about the tracked object's half-width).

    Examples:
        >>> tracker = RouteTracker(half_length=0.06)
        >>> tracker.reset((-0.05, 0.0))
        >>> [tracker.update(p) for p in [(-0.05, -0.09), (0.04, -0.09)]]
        ['none', 'right']
    """

    def __init__(self, half_length: float, margin: float = 0.0) -> None:
        self.half_length = _positive("RouteTracker.half_length", half_length)
        if not (math.isfinite(margin) and margin >= 0):
            raise ValueError(
                f"RouteTracker: `margin` must be zero or a positive number of metres, got {margin!r}."
            )
        self.margin = float(margin)
        self._last: tuple[float, float] | None = None
        self.route: Route = "none"

    def reset(self, start: npt.ArrayLike) -> None:
        """Start a new path at `start`, a `(u, v)` point; the route is `none`."""
        self._last = _uv(start)
        self.route = "none"

    def update(self, point: npt.ArrayLike) -> Route:
        """Move to the next `(u, v)` point and return the route so far.

        Raises:
            RuntimeError: If `reset` was never called.
        """
        if self._last is None:
            raise RuntimeError("RouteTracker.update(): call reset() with the path's first point first.")
        (u0, v0), (u1, v1) = self._last, _uv(point)
        self._last = (u1, v1)
        if u0 <= 0.0 < u1:  # near to far: where along the wall's line did it cross?
            crossing = v0 + (v1 - v0) * (-u0 / (u1 - u0))
            if crossing > self.half_length + self.margin:
                self.route = "left"
            elif crossing < -(self.half_length + self.margin):
                self.route = "right"
            else:
                self.route = "none"
        elif u1 <= 0.0 < u0:  # back to the near side
            self.route = "none"
        return self.route


def classify_route(path: npt.ArrayLike, half_length: float, margin: float = 0.0) -> Route:
    """The route of a whole path of `(u, v)` points (what `RouteTracker` reports after its last point).

    Raises:
        ValueError: If `path` is empty or its rows are not `(u, v)` pairs.
    """
    points = np.asarray(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 2:  # noqa: PLR2004
        raise ValueError(
            f"classify_route: `path` must be a non-empty list of (u, v) points, got {points.shape}."
        )
    tracker = RouteTracker(half_length, margin)
    tracker.reset(points[0])
    for point in points[1:]:
        tracker.update(point)
    return tracker.route


def _uv(point: npt.ArrayLike) -> tuple[float, float]:
    values = np.asarray(point, dtype=np.float64).reshape(-1)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError(f"A route point must be a finite (u, v) pair in the wall's frame, got {values!r}.")
    return float(values[0]), float(values[1])
