# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""IK through [mink](https://github.com/kevinzakka/mink), behind the same interface as `DampedLeastSquaresIK`.

mink poses differential IK as a small quadratic program: each step finds the joint velocity that best reduces
the weighted task errors subject to the joint limits as hard inequality constraints, solved here with DAQP.
`MinkIK` runs that step to convergence on a private `mink.Configuration` of the given model, keeps every
degree of freedom outside the arm chain (gripper, free objects) frozen, measures errors with the same
`KinematicChain` as `DampedLeastSquaresIK`, and uses the same seeded restarts, so the two solvers can be
compared target for target.

mink is an optional extra (`benchtop-sim[mink]`, see ADR-016): it brings `qpsolvers`, which is
LGPL-3.0-or-later, so the default install leaves it out and nothing else in Benchtop Lab needs it.

Examples:
    >>> from benchtop_sim import SceneSpec
    >>> solver = MinkIK(SceneSpec().build())
    >>> result = solver.solve(IKTarget(position=(0.25, 0.05, 0.10)))
    >>> result.converged
    True
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

try:
    import mink
except ImportError as error:
    raise ImportError(
        "benchtop_sim.ik_mink needs the optional mink extra, which is not installed. In a Benchtop Lab "
        "checkout, run `uv sync --all-packages --all-groups` (the dev group includes the extra) or "
        "`uv pip install -e 'packages/benchtop-sim[mink]'`. Or use benchtop_sim.ik.DampedLeastSquaresIK, "
        "which needs nothing extra."
    ) from error

from benchtop_sim.ik import IKOptions, IKTarget, RestartingSolver
from benchtop_sim.kinematics import TCP_SITE, KinematicChain

if TYPE_CHECKING:
    import mujoco

    from benchtop_sim.geometry import FloatArray

__all__ = ["MINK_OPTIONS", "QP_SOLVER", "MinkIK"]

QP_SOLVER: Final[str] = "daqp"
"""The quadratic-program backend (DAQP, MIT licence), installed with mink."""

MINK_OPTIONS: Final[IKOptions] = IKOptions(damping=1e-3)
"""Default settings of `MinkIK`: lighter damping than `DampedLeastSquaresIK`, whose damping adapts."""

_DT: Final[float] = 1.0  # one step integrates a full velocity: each iteration is a damped Gauss-Newton step
_PROGRESS: Final[float] = 1e-10  # a step must lower the weighted error by this much to count as progress
_PATIENCE: Final[int] = 5  # steps without progress before an attempt gives up


class MinkIK(RestartingSolver):
    """IK solved with mink's quadratic-programming differential IK.

    `IKOptions.damping` (`lambda`, fixed here) enters `mink.solve_ik` as its Levenberg-Marquardt damping
    `lambda^2`, `max_step` caps
    the change of any arm joint per iteration and `orientation_weight` is the cost of the orientation task
    relative to the position task.

    Args:
        model: The compiled model (a scene or the stand-alone arm). It is only read; the solver works on its
            own `MjData`.
        site: The end site, by default the SO-101 tool-centre point.
        options: Solver settings, shared with `DampedLeastSquaresIK`; `None` uses `MINK_OPTIONS`.

    A `MinkIK` keeps a private `mink.Configuration` and task targets that every solve overwrites, so it is not
    thread-safe: use one instance per thread (`DampedLeastSquaresIK` has no such state).
    """

    def __init__(self, model: mujoco.MjModel, site: str = TCP_SITE, options: IKOptions | None = None) -> None:
        super().__init__(KinematicChain.from_model(model, site), options or MINK_OPTIONS)
        self._configuration = mink.Configuration(model)
        self._qpos = np.array(model.qpos0, dtype=np.float64)
        weight = self.options.orientation_weight
        self._frame = mink.FrameTask(site, "site", position_cost=1.0, orientation_cost=0.0)
        self._pose = mink.FrameTask(site, "site", position_cost=1.0, orientation_cost=weight)
        self._axis = mink.AxisAlignTask(site, "site", cost=weight)
        self._limits: list[mink.Limit] = [mink.ConfigurationLimit(model)]
        arm = set(self.chain.dof_indices)
        frozen = [dof for dof in range(model.nv) if dof not in arm]
        self._constraints: list[mink.Task] = [mink.DofFreezingTask(model, frozen)] if frozen else []

    def _tasks(self, target: IKTarget) -> list[mink.Task]:
        current = self._configuration.get_transform_frame_to_world(self.chain.site, "site")
        if target.rotation is not None:
            rotation = mink.SO3.from_matrix(np.ascontiguousarray(target.rotation))
            self._pose.set_target(mink.SE3.from_rotation_and_translation(rotation, target.position))
            return [self._pose]
        # Position task only: keep the current orientation as the frame target so that the SE(3) error has
        # no rotation part leaking into its translation part.
        self._frame.set_target(mink.SE3.from_rotation_and_translation(current.rotation(), target.position))
        if target.align is None:
            return [self._frame]
        self._axis.set_axis(target.align.axis)
        self._axis.set_target(target.align.direction)
        return [self._frame, self._axis]

    def _attempt(self, target: IKTarget, start: FloatArray) -> tuple[FloatArray, float, float, float, int]:
        chain, options = self.chain, self.options
        indices = list(chain.qpos_indices)
        dofs = list(chain.dof_indices)
        qpos = self._qpos.copy()
        qpos[indices] = np.clip(start, chain.lower, chain.upper)
        self._configuration.update(qpos)
        q = qpos[indices]
        best = (q, *self._errors(target, q))
        iterations = stalled = 0
        while iterations < options.max_iterations and not self._converged(target, best[2], best[3]):
            iterations += 1
            velocity = mink.solve_ik(
                self._configuration,
                self._tasks(target),
                _DT,
                QP_SOLVER,
                damping=options.damping**2,
                limits=self._limits,
                constraints=self._constraints or None,
            )
            largest = float(np.max(np.abs(velocity[dofs])))
            if largest > options.max_step:
                velocity = velocity * (options.max_step / largest)
            self._configuration.integrate_inplace(velocity, _DT)
            # The QP keeps the limits up to solver tolerance; clip so results are always inside them.
            q = np.clip(self._configuration.q[indices], chain.lower, chain.upper)
            qpos = self._configuration.q.copy()
            qpos[indices] = q
            self._configuration.update(qpos)  # continue from the clipped configuration
            current = (q, *self._errors(target, q))
            if self._converged(target, current[2], current[3]):
                best = current  # a converged iterate wins even over a near miss with lower weighted cost
                break
            if current[1] < best[1] - _PROGRESS:
                best, stalled = current, 0
            else:
                best = min(best, current, key=lambda item: item[1])
                stalled += 1
                if stalled >= _PATIENCE:
                    break  # no progress: a local minimum or a limit corner
        return (*best, iterations)
