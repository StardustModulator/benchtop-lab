# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Where an object is and whether it has come to rest: regions, containment and the resting window.

**Regions.** A target region is a box (`BoxRegion`) or an upright cylinder (`CylinderRegion`), given in the
world frame or in the frame of a named body, so a region inside a randomly placed bin or around a goal
marker follows that body. Both shapes are convex, so the region's height limits are the "below a height
threshold" part of a placement check (PLAN §6.3): an object held above a bin is outside a region that ends
at the bin's rim.

**Containment.** `in_region(..., whole=False)` tests the object's centre (the origin of its body frame,
where `benchtop_sim.builder` puts the centre of every task object). `whole=True` requires every geom of the
object to be inside, using `benchtop_sim.extent.object_extents`: exact for boxes, spheres and capsules at any
orientation, slightly strict for cylinders and ellipsoids, bounding-box corners for meshes. A region that
sits on a surface should reach a little below it (about 1 mm), because a resting object sinks a fraction
of a millimetre into the table (soft contacts); more slack would let a partly tunnelled object pass.

**Resting.** `RestingTracker` counts consecutive control steps in which the object's linear speed is below
`max_speed_mps` (1 cm/s by default) and reports resting once the count reaches `steps` (10 by default).
Each step it looks at *two* speeds and both must be below the limit: the instantaneous speed MuJoCo
reports, and the distance the centre moved since the previous step divided by the elapsed time. The second
catches motion the first misses: an object at the top of its flight (zero velocity for an instant), one that
oscillates in step with the control rate, or one that was moved by writing `qpos` directly.

Examples:
    >>> import mujoco
    >>> from benchtop_sim.scene import ObjectSpec, SceneSpec
    >>> cube = ObjectSpec("cube", "box", (0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.0149))
    >>> model = SceneSpec(objects=(cube,)).build()
    >>> data = mujoco.MjData(model)
    >>> mujoco.mj_forward(model, data)
    >>> goal = BoxRegion(center=(0.25, 0.0, 0.03), half_size=(0.04, 0.04, 0.03))
    >>> in_region(model, data, "cube", goal), in_region(model, data, "cube", goal, whole=True)
    (True, False)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np

from benchtop_sim.extent import object_body, object_extents
from benchtop_sim.stages import HoldWindow

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = [
    "DEFAULT_RESTING_STEPS",
    "RESTING_SPEED_MPS",
    "BoxRegion",
    "CylinderRegion",
    "PlacementRegion",
    "RestingTracker",
    "in_region",
    "object_position",
    "object_speed",
]

type Vec3 = tuple[float, float, float]
type FloatArray = npt.NDArray[np.float64]

RESTING_SPEED_MPS: Final[float] = 0.01
"""Speed below which an object counts as still: 1 cm/s (PLAN §6.3)."""
DEFAULT_RESTING_STEPS: Final[int] = 10
"""Consecutive still control steps before an object counts as resting (PLAN §6.3)."""


def object_position(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> FloatArray:
    """The world position of the object's centre (its body frame origin), metres; a copy.

    Raises:
        ValueError: If `obj` is not a body of the model.
    """
    return np.array(data.xpos[object_body(model, obj)], dtype=np.float64)


def object_speed(model: mujoco.MjModel, data: mujoco.MjData, obj: str) -> float:
    """Linear speed of the object's centre in the world frame, metres per second.

    Raises:
        ValueError: If `obj` is not a body of the model.
    """
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, object_body(model, obj), velocity, 0)
    return float(np.linalg.norm(velocity[3:]))


def _vec(owner: str, name: str, values: object) -> Vec3:
    try:
        numbers = tuple(float(v) for v in values)  # type: ignore[attr-defined]
    except (TypeError, ValueError):
        numbers = ()
    if len(numbers) != 3 or not all(math.isfinite(v) for v in numbers):  # noqa: PLR2004
        raise ValueError(f"{owner}: `{name}` must be three finite numbers (metres), got {values!r}.")
    return numbers[0], numbers[1], numbers[2]


def _positive(owner: str, name: str, value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{owner}: `{name}` must be a positive number of metres, got {value!r}.")
    return number


def _inset(value: float) -> float:
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"contains: `inset` must be zero or a positive number of metres, got {value!r}.")
    return float(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Framed:
    center: Vec3
    frame: str | None = None

    def to_local(self, model: mujoco.MjModel, data: mujoco.MjData, points: npt.ArrayLike) -> FloatArray:
        """Points relative to the region's centre, in the region's axes (world or the frame body's)."""
        world = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if self.frame is None:
            return np.asarray(world - np.asarray(self.center), dtype=np.float64)
        index = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.frame))
        if index < 0:
            raise ValueError(
                f"{type(self).__name__}: no body named {self.frame!r} for the region's frame. Name a body "
                "of the scene, or use frame=None for world coordinates."
            )
        rot = data.xmat[index].reshape(3, 3)
        return np.asarray((world - data.xpos[index]) @ rot - np.asarray(self.center), dtype=np.float64)


@dataclass(frozen=True, slots=True, kw_only=True)
class BoxRegion(_Framed):
    """A box-shaped target region, e.g. the inside of a bin.

    Attributes:
        center: Centre of the box in the frame (metres).
        half_size: Half-lengths along the frame's x, y and z axes, all positive.
        frame: Name of the body whose frame the region is given in, or `None` for the world frame.

    Examples:
        >>> BoxRegion(center=(0.3, 0.0, 0.03), half_size=(0.05, 0.05, 0.03)).half_size
        (0.05, 0.05, 0.03)
    """

    half_size: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _vec("BoxRegion", "center", self.center))
        half = _vec("BoxRegion", "half_size", self.half_size)
        object.__setattr__(self, "half_size", tuple(_positive("BoxRegion", "half_size", v) for v in half))

    def contains(
        self, model: mujoco.MjModel, data: mujoco.MjData, points: npt.ArrayLike, *, inset: float = 0.0
    ) -> npt.NDArray[np.bool_]:
        """For each world point (shape `(n, 3)` or `(3,)`), whether it lies inside or on the box.

        Args:
            model: The compiled model.
            data: The current state (for the frame body's pose).
            points: World positions, metres.
            inset: Shrink the box by this much on every face first, metres: a ball of this radius around
                a point is inside the box exactly when the point is inside the shrunk box.

        Raises:
            ValueError: If `inset` is negative or not finite, or the frame body is missing.
        """
        margin = _inset(inset)
        local = self.to_local(model, data, points)
        return np.asarray(np.all(np.abs(local) <= np.asarray(self.half_size) - margin, axis=1))


@dataclass(frozen=True, slots=True, kw_only=True)
class CylinderRegion(_Framed):
    """An upright cylindrical target region, e.g. a round goal patch on the table.

    Attributes:
        center: Centre of the cylinder in the frame (metres); the axis is the frame's z axis.
        radius: Radius, positive.
        half_height: Half of the height along the axis, positive.
        frame: Name of the body whose frame the region is given in, or `None` for the world frame.

    Examples:
        >>> CylinderRegion(center=(0.3, 0.1, 0.02), radius=0.04, half_height=0.02).radius
        0.04
    """

    radius: float
    half_height: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", _vec("CylinderRegion", "center", self.center))
        object.__setattr__(self, "radius", _positive("CylinderRegion", "radius", self.radius))
        object.__setattr__(self, "half_height", _positive("CylinderRegion", "half_height", self.half_height))

    def contains(
        self, model: mujoco.MjModel, data: mujoco.MjData, points: npt.ArrayLike, *, inset: float = 0.0
    ) -> npt.NDArray[np.bool_]:
        """For each world point (shape `(n, 3)` or `(3,)`), whether it lies inside or on the cylinder.

        Args:
            model: The compiled model.
            data: The current state (for the frame body's pose).
            points: World positions, metres.
            inset: Shrink the radius and both ends by this much first, metres (see `BoxRegion.contains`).

        Raises:
            ValueError: If `inset` is negative or not finite, or the frame body is missing.
        """
        margin = _inset(inset)
        local = self.to_local(model, data, points)
        radial = np.hypot(local[:, 0], local[:, 1])
        return np.asarray(
            (radial <= self.radius - margin) & (np.abs(local[:, 2]) <= self.half_height - margin)
        )


type PlacementRegion = BoxRegion | CylinderRegion


def in_region(
    model: mujoco.MjModel, data: mujoco.MjData, obj: str, region: PlacementRegion, *, whole: bool = False
) -> bool:
    """Whether the object is inside the region (see the module docstring).

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward`, `mj_kinematics` or `mj_step`.
        obj: Name of the object's body.
        region: The target region.
        whole: `False` tests the object's centre; `True` every geom of the object (its extents).

    Raises:
        ValueError: If `obj` or the region's frame body is not in the model.
    """
    if not whole:
        return bool(region.contains(model, data, object_position(model, data, obj)).all())
    return all(
        bool(region.contains(model, data, extent.points, inset=extent.radius).all())
        for extent in object_extents(model, data, obj)
    )


class RestingTracker:
    """Counts consecutive still control steps of one object (see the module docstring).

    Call `reset` with the episode's initial state, then `update` exactly once per control step.

    Args:
        obj: Name of the object's body.
        max_speed_mps: Both speeds must be strictly below this, metres per second.
        steps: Consecutive still steps needed, at least 1.

    Attributes:
        speed_mps: The larger of the two speeds at the last update (`nan` before the first).

    Examples:
        >>> tracker = RestingTracker("cube", steps=10)
        >>> tracker.max_speed_mps, tracker.steps
        (0.01, 10)
    """

    def __init__(
        self, obj: str, *, max_speed_mps: float = RESTING_SPEED_MPS, steps: int = DEFAULT_RESTING_STEPS
    ) -> None:
        if not (math.isfinite(max_speed_mps) and max_speed_mps > 0):
            raise ValueError(f"RestingTracker: `max_speed_mps` must be positive, got {max_speed_mps!r}.")
        if not HoldWindow.valid_steps(steps):
            raise ValueError(
                f"RestingTracker: `steps` must be a positive whole number of steps, got {steps!r}."
            )
        self.obj = obj
        self.max_speed_mps = float(max_speed_mps)
        self._window = HoldWindow(steps)
        self._position: FloatArray | None = None
        self._time = math.nan
        self.speed_mps = math.nan

    @property
    def steps(self) -> int:
        """Consecutive still steps needed."""
        return self._window.steps

    @property
    def count(self) -> int:
        """Consecutive still steps so far."""
        return self._window.count

    @property
    def resting(self) -> bool:
        """Whether the object has been still for `steps` consecutive steps at the last update."""
        return self._window.done

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Start a new episode from the initial state: the count goes back to zero.

        Raises:
            ValueError: If the object is not in the model.
        """
        self._position = object_position(model, data, self.obj)
        self._time = float(data.time)
        self._window.reset()
        self.speed_mps = math.nan

    def update(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """Account for one control step and return whether the object is resting now.

        Raises:
            RuntimeError: If `reset` was not called first.
            ValueError: If simulation time did not advance since the last call (called twice for one
                state, or the state was rewound without `reset`).
        """
        if self._position is None:
            raise RuntimeError(
                "RestingTracker.update: call reset(model, data) at the start of the episode first."
            )
        time = float(data.time)
        elapsed = time - self._time
        if not elapsed > 0:
            raise ValueError(
                f"RestingTracker.update: simulation time went from {self._time!r} to {time!r} s; call update "
                "once per control step, and reset(model, data) when a new episode starts."
            )
        position = object_position(model, data, self.obj)
        displacement_speed = float(np.linalg.norm(position - self._position)) / elapsed
        self.speed_mps = max(object_speed(model, data, self.obj), displacement_speed)
        self._position = position
        self._time = time
        return self._window.update(self.speed_mps < self.max_speed_mps)
