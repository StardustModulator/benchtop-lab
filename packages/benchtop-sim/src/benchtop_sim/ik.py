# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
r"""Inverse kinematics by damped least squares, inside the joint limits.

The SO-101 arm has five joints, one fewer than a full 3-D pose needs, so a target says how much of the pose it
constrains (an `IKTarget`):

* **position only** (3 equations): the tool-centre point goes to a point, orientation free;
* **position and axis** (5 equations): the point plus the direction of one tool axis, for example "fingers
  pointing straight down", leaving the roll about that axis free. This fits a 5-joint arm exactly. On the
  SO-101 a straight-down approach works only close to the table (at 15 to 30 cm reach it solves 5 cm above
  the table top but not 10 cm, where `wrist_flex` is at its limit); approach from an angle higher up;
* **full pose** (6 equations): solved in the least-squares sense; it is reachable only for poses the arm can
  actually take, such as the pose of another configuration.

`DampedLeastSquaresIK` is a Levenberg-Marquardt iteration. Each step solves

$$\Delta q = J^\top \left(J J^\top + \lambda^2 I\right)^{-1} e$$

for the weighted task error $e$ and the task Jacobian $J$, and keeps the step only if the error shrinks
(otherwise it raises the damping $\lambda$ and tries a shorter step). A joint whose step would cross a limit
is moved onto the limit and the other joints are solved again, so every iterate stays inside the limits. If
the start configuration does not converge, the solver restarts from configurations drawn from a seeded
generator, so a solve is a pure function of the target, the start configuration and the options.

Examples:
    >>> from benchtop_sim.kinematics import APPROACH_AXIS, so101_chain
    >>> chain = so101_chain()
    >>> solver = DampedLeastSquaresIK(chain)
    >>> target = IKTarget(
    ...     position=(0.25, 0.0, 0.05), align=AxisAlignment(axis=APPROACH_AXIS, direction=(0, 0, -1))
    ... )
    >>> result = solver.solve(target)
    >>> result.converged, bool(result.position_error < 1e-4)
    (True, True)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Protocol

import numpy as np
import numpy.typing as npt

from benchtop_sim.geometry import Pose, rotation_log
from benchtop_sim.kinematics import KinematicChain, arm_lerobot

if TYPE_CHECKING:
    from benchtop_sim.geometry import FloatArray

__all__ = [
    "AxisAlignment",
    "DampedLeastSquaresIK",
    "IKOptions",
    "IKResult",
    "IKSolver",
    "IKTarget",
    "RestartingSolver",
    "TargetKind",
    "orientation_residual",
]

TargetKind = Literal["position", "axis", "pose"]

_MAX_DAMPING: Final[float] = 1e3  # beyond this no step reduces the error: a local minimum
_MIN_DAMPING: Final[float] = 1e-6
_TINY: Final[float] = 1e-12  # below this a vector counts as zero
_MOSTLY_X: Final[float] = 0.9  # a unit vector with |x| above this is crossed with +y instead of +x
_STALL: Final[float] = (
    1e-10  # an accepted step that improves the weighted error by less than this has stalled
)


def _vector(name: str, value: npt.ArrayLike, *, unit: bool = False) -> FloatArray:
    array = np.array(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"`{name}` must be three finite numbers, got {value!r}.")
    if unit:
        norm = float(np.linalg.norm(array))
        if norm < _TINY:
            raise ValueError(f"`{name}` is a direction and must not be the zero vector.")
        array /= norm
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True, eq=False, init=False)
class AxisAlignment:
    """Point one axis of the tool frame along a world direction; the roll about it stays free.

    Attributes:
        axis: The axis in the tool (site) frame; normalised on construction. For the SO-101 `gripperframe`,
            `benchtop_sim.kinematics.APPROACH_AXIS` (`+x`) points out of the gripper between the fingertips.
        direction: The world direction the axis should point along; normalised on construction.
    """

    axis: FloatArray
    direction: FloatArray

    def __init__(self, axis: npt.ArrayLike, direction: npt.ArrayLike) -> None:
        object.__setattr__(self, "axis", _vector("axis", axis, unit=True))
        object.__setattr__(self, "direction", _vector("direction", direction, unit=True))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class IKTarget:
    """What the tool frame should reach, in the world frame of the chain's model.

    Attributes:
        position: Target position of the tool-centre point, metres.
        rotation: Optional target rotation matrix of the tool frame (a full-pose target).
        align: Optional axis alignment (a position-and-axis target). At most one of `rotation` and `align`.
    """

    position: FloatArray
    rotation: FloatArray | None = None
    align: AxisAlignment | None = None

    def __init__(
        self,
        position: npt.ArrayLike,
        rotation: npt.ArrayLike | None = None,
        align: AxisAlignment | None = None,
    ) -> None:
        if rotation is not None and align is not None:
            raise ValueError(
                "An IKTarget takes either a full `rotation` or an `align` axis, not both: a full rotation "
                "already fixes every axis."
            )
        object.__setattr__(self, "position", _vector("position", position))
        # Pose validates the rotation (shape, finite, orthonormal, right-handed).
        object.__setattr__(
            self, "rotation", None if rotation is None else Pose(self.position, rotation).rotation
        )
        object.__setattr__(self, "align", align)

    @classmethod
    def from_pose(cls, pose: Pose) -> IKTarget:
        """Return a full-pose target for `pose` (for example the forward kinematics of a configuration)."""
        return cls(position=pose.position, rotation=pose.rotation)

    @property
    def kind(self) -> TargetKind:
        """`"position"`, `"axis"` or `"pose"`: how much of the tool pose the target constrains."""
        if self.rotation is not None:
            return "pose"
        return "axis" if self.align is not None else "position"


@dataclass(frozen=True, slots=True)
class IKOptions:
    """Settings of the damped-least-squares solver.

    Attributes:
        max_iterations: Iteration budget per attempt (accepted and rejected steps both count).
        position_tolerance: Converged when the position error is at most this many metres.
        orientation_tolerance: Converged when the orientation error is at most this many radians (ignored for
            position-only targets).
        orientation_weight: Metres of position error that weigh as much as one radian of orientation error.
        damping: Initial damping `lambda`, metres; it adapts during the solve.
        max_step: Largest change of any joint in one step, radians.
        restarts: Extra attempts from seeded random configurations when the first one does not converge.
        seed: Seed of the generator that draws restart configurations.
    """

    max_iterations: int = 100
    position_tolerance: float = 1e-4
    orientation_tolerance: float = 1e-3
    orientation_weight: float = 0.1
    damping: float = 1e-2
    max_step: float = 0.3
    restarts: int = 10
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError(f"IKOptions: `max_iterations` must be at least 1, got {self.max_iterations}.")
        if self.restarts < 0:
            raise ValueError(f"IKOptions: `restarts` must be zero or more, got {self.restarts}.")
        for name in (
            "position_tolerance",
            "orientation_tolerance",
            "orientation_weight",
            "damping",
            "max_step",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"IKOptions: `{name}` must be a positive finite number, got {value!r}.")


@dataclass(frozen=True, slots=True, eq=False)
class IKResult:
    """The outcome of one IK solve.

    Attributes:
        q: Joint angles in radians, in the chain's joint order, always inside the limits (read-only).
        position_error: Distance from the reached tool-centre point to the target, metres.
        orientation_error: Angle between the reached and the target orientation (or axis), radians; 0 for
            position-only targets.
        converged: Whether both errors are within the solver's tolerances.
        iterations: Steps taken over all attempts.
        attempts: Attempts made: 1 for the start configuration plus any restarts used.
    """

    q: FloatArray
    position_error: float
    orientation_error: float
    converged: bool
    iterations: int
    attempts: int

    def lerobot(self, gripper: float) -> FloatArray:
        """Return the solution as a six-value LeRobot action (degrees) with this gripper opening."""
        return arm_lerobot(self.q, gripper)


class IKSolver(Protocol):
    """Anything that solves IK for a `KinematicChain`, such as `DampedLeastSquaresIK` and `ik_mink.MinkIK`."""

    @property
    def chain(self) -> KinematicChain:
        """The chain whose joint angles the solver returns."""
        ...

    def solve(self, target: IKTarget, start: npt.ArrayLike | None = None) -> IKResult:
        """Solve for `target` starting from `start` (radians; `None` means the middle of the joint limits)."""
        ...


def _perpendicular(vector: FloatArray) -> FloatArray:
    helper = np.array([1.0, 0.0, 0.0]) if abs(vector[0]) < _MOSTLY_X else np.array([0.0, 1.0, 0.0])
    normal = np.cross(vector, helper)
    return np.asarray(normal / np.linalg.norm(normal), dtype=np.float64)


def orientation_residual(target: IKTarget, rotation: FloatArray) -> tuple[FloatArray, FloatArray | None]:
    """Return the world-frame rotation vector still needed to reach the target's orientation.

    For an axis alignment it also returns the projector that removes rotation about the tool axis, the
    direction the target leaves free. Position-only targets give a zero vector and no projector.

    Args:
        target: The IK target.
        rotation: The tool frame's current rotation matrix.

    Returns:
        The rotation vector `(3,)` (its norm is the orientation error in radians) and the projector
        `(3, 3)` or `None`.
    """
    if target.rotation is not None:
        return rotation_log(target.rotation @ rotation.T), None
    if target.align is None:
        return np.zeros(3), None
    current = rotation @ target.align.axis
    wanted = target.align.direction
    cross = np.cross(current, wanted)
    sin, cos = float(np.linalg.norm(cross)), float(current @ wanted)
    angle = math.atan2(sin, cos)
    if sin > _TINY:
        residual = cross * (angle / sin)
    elif cos < 0.0:  # pointing exactly the wrong way: any perpendicular axis is a shortest rotation
        residual = _perpendicular(current) * math.pi
    else:
        residual = np.zeros(3)
    projector = np.asarray(np.eye(3) - np.outer(current, current), dtype=np.float64)
    return np.asarray(residual, dtype=np.float64), projector


class RestartingSolver(ABC):
    """Shared part of the IK solvers: error measures, convergence test and seeded restarts.

    Subclasses implement `_attempt`, one local solve from a start configuration.

    Args:
        chain: The kinematic chain to solve for.
        options: Solver settings.
    """

    def __init__(self, chain: KinematicChain, options: IKOptions | None = None) -> None:
        self._chain = chain
        self.options = options or IKOptions()

    @property
    def chain(self) -> KinematicChain:
        """The chain whose joint angles the solver returns."""
        return self._chain

    def _errors(self, target: IKTarget, q: FloatArray) -> tuple[float, float, float]:
        """Weighted error, position error (m) and orientation error (rad) at `q`."""
        position, rotation = self._chain.site_pose(q)
        position_error = float(np.linalg.norm(target.position - position))
        orientation_error = float(np.linalg.norm(orientation_residual(target, rotation)[0]))
        weighted = math.hypot(position_error, self.options.orientation_weight * orientation_error)
        return weighted, position_error, orientation_error

    def _converged(self, target: IKTarget, position_error: float, orientation_error: float) -> bool:
        if position_error > self.options.position_tolerance:
            return False
        return target.kind == "position" or orientation_error <= self.options.orientation_tolerance

    @abstractmethod
    def _attempt(self, target: IKTarget, start: FloatArray) -> tuple[FloatArray, float, float, float, int]:
        """One local solve: final `q`, its weighted, position and orientation errors, and the steps taken."""

    def solve(self, target: IKTarget, start: npt.ArrayLike | None = None) -> IKResult:
        """Solve for `target`.

        Args:
            target: Where the tool frame should go.
            start: Start configuration in radians (clipped to the limits). `None` starts from the middle
                of the limits. Starting from the arm's current configuration gives the nearest solution.

        Returns:
            The best solution found. Check `converged`: an unreachable target returns the closest
            configuration found, with `converged=False` and its remaining errors.

        Raises:
            ValueError: If `start` has the wrong length or is not finite.
        """
        chain = self._chain
        first = (chain.lower + chain.upper) / 2.0 if start is None else chain.clip(start)
        starts = [first]
        rng: np.random.Generator | None = None
        best: tuple[FloatArray, float, float, float] | None = None
        total = 0
        attempt = 0
        for attempt in range(1, self.options.restarts + 2):
            if attempt > 1:
                rng = rng or np.random.default_rng(self.options.seed)
                starts.append(chain.random_configurations(rng, 1)[0])
            q, cost, position_error, orientation_error, iterations = self._attempt(target, starts[-1])
            total += iterations
            if self._converged(target, position_error, orientation_error):
                # A converged attempt always wins, even if an earlier near miss had a lower weighted cost.
                best = (q, cost, position_error, orientation_error)
                break
            if best is None or cost < best[1]:
                best = (q, cost, position_error, orientation_error)
        assert best is not None  # noqa: S101 - the loop runs at least once
        q, _, position_error, orientation_error = best
        q = q.copy()
        q.setflags(write=False)
        return IKResult(
            q=q,
            position_error=position_error,
            orientation_error=orientation_error,
            converged=self._converged(target, position_error, orientation_error),
            iterations=total,
            attempts=attempt,
        )


class DampedLeastSquaresIK(RestartingSolver):
    """Damped-least-squares (Levenberg-Marquardt) IK with joint limits and seeded restarts.

    Args:
        chain: The kinematic chain to solve for.
        options: Solver settings.
    """

    def _system(self, target: IKTarget, q: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The stacked, weighted task error and Jacobian at `q`."""
        position, rotation, jac = self._chain.pose_and_jacobian(q)
        if target.kind == "position":
            return target.position - position, jac[:3]
        residual, projector = orientation_residual(target, rotation)
        angular = jac[3:] if projector is None else projector @ jac[3:]
        weight = self.options.orientation_weight
        return np.concatenate((target.position - position, weight * residual)), np.vstack(
            (jac[:3], weight * angular)
        )

    def _step(self, q: FloatArray, error: FloatArray, jac: FloatArray, damping: float) -> FloatArray:
        """One damped least-squares step that ends inside the joint limits.

        A joint whose step would cross a limit moves exactly onto the limit and drops out; the
        remaining joints are solved again for the error left (an active-set loop, one pass per joint).
        """
        chain = self._chain
        free = np.ones(chain.dof, dtype=bool)
        step = np.zeros(chain.dof)
        residual = error
        identity = np.eye(len(error))
        for _ in range(chain.dof):
            columns = jac[:, free]
            step[free] = columns.T @ np.linalg.solve(columns @ columns.T + damping**2 * identity, residual)
            reached = q + step
            over = free & ((reached < chain.lower) | (reached > chain.upper))
            if not over.any():
                break
            step[over] = np.clip(reached[over], chain.lower[over], chain.upper[over]) - q[over]
            free &= ~over
            if not free.any():
                break
            residual = error - jac[:, ~free] @ step[~free]
        largest = float(np.max(np.abs(step)))
        if largest > self.options.max_step:
            step *= self.options.max_step / largest
        return step

    def _attempt(self, target: IKTarget, start: FloatArray) -> tuple[FloatArray, float, float, float, int]:
        options, chain = self.options, self._chain
        q = np.clip(start, chain.lower, chain.upper)
        cost, position_error, orientation_error = self._errors(target, q)
        damping = options.damping
        iterations = 0
        while iterations < options.max_iterations and not self._converged(
            target, position_error, orientation_error
        ):
            iterations += 1
            error, jac = self._system(target, q)
            candidate = np.clip(q + self._step(q, error, jac, damping), chain.lower, chain.upper)
            new_cost, new_position_error, new_orientation_error = self._errors(target, candidate)
            if new_cost < cost or self._converged(target, new_position_error, new_orientation_error):
                stalled = cost - new_cost < _STALL
                q, cost, position_error, orientation_error = (
                    candidate,
                    new_cost,
                    new_position_error,
                    new_orientation_error,
                )
                damping = max(damping * 0.5, _MIN_DAMPING)
                if stalled:
                    break
            else:
                damping *= 4.0
                if damping > _MAX_DAMPING:
                    break
        return q, cost, position_error, orientation_error, iterations
