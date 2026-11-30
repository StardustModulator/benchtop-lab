# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The mink wrapper meets the same acceptance bar as damped least squares and leaves other joints alone."""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest

from benchtop_sim import SceneSpec
from benchtop_sim.geometry import rotation_angle
from benchtop_sim.ik import AxisAlignment, DampedLeastSquaresIK, IKOptions, IKSolver, IKTarget
from benchtop_sim.ik_mink import MINK_OPTIONS, QP_SOLVER, MinkIK
from benchtop_sim.kinematics import APPROACH_AXIS, arm_radians, so101_chain
from benchtop_sim.reachability import sample_reachable_targets
from benchtop_sim.scene import ObjectSpec, RobotSpec
from benchtop_sim.so101 import HOME

MODEL = SceneSpec().build()
SOLVER = MinkIK(MODEL)
START = arm_radians(HOME)


@pytest.mark.parametrize("kind", ["position", "axis", "pose"])
def test_acceptance_median_error_under_5_mm_on_reachable_targets(kind: str) -> None:
    targets = sample_reachable_targets(SOLVER.chain, 100, np.random.default_rng(2027))
    errors = []
    for position, rotation in zip(targets.positions, targets.rotations, strict=True):
        if kind == "position":
            target = IKTarget(position)
        elif kind == "axis":
            target = IKTarget(
                position, align=AxisAlignment(APPROACH_AXIS, rotation @ np.array(APPROACH_AXIS))
            )
        else:
            target = IKTarget(position, rotation=rotation)
        result = SOLVER.solve(target, START)
        assert SOLVER.chain.within_limits(result.q)
        errors.append(result.position_error)
    assert float(np.median(errors)) < 0.005
    assert float(np.mean(np.array(errors) < 0.01)) >= 0.95


def test_pose_solution_matches_the_target_and_dls() -> None:
    q = np.radians([25.0, -20.0, 40.0, 30.0, 15.0])
    pose = so101_chain().fk(q)
    target = IKTarget.from_pose(pose)
    mink_result = SOLVER.solve(target, START)
    dls_result = DampedLeastSquaresIK(so101_chain()).solve(target, START)
    assert mink_result.converged
    assert dls_result.converged
    reached = SOLVER.chain.fk(mink_result.q)
    assert float(np.linalg.norm(reached.position - pose.position)) <= MINK_OPTIONS.position_tolerance
    assert rotation_angle(reached.rotation, pose.rotation) <= MINK_OPTIONS.orientation_tolerance
    # The same start and target lead both solvers to the same branch of the solution.
    assert float(np.max(np.abs(mink_result.q - dls_result.q))) < np.radians(1.0)


def test_free_objects_and_the_gripper_are_frozen() -> None:
    cube = ObjectSpec(name="cube", shape="box", size=(0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.015))
    model = SceneSpec(
        objects=(cube,), robot=RobotSpec(mount_pos=(0.05, 0.0, 0.0), mount_yaw_deg=20.0)
    ).build()
    assert model.nv == 6 + 6
    solver = MinkIK(model)
    target = IKTarget((0.28, 0.1, 0.08))
    result = solver.solve(target, START)
    assert result.converged
    # mink moved only the arm: the private configuration still has the cube and gripper at their defaults.
    qpos = solver._configuration.q
    np.testing.assert_allclose(qpos[5:], model.qpos0[5:], atol=1e-9)


def test_unreachable_target_is_reported_not_converged() -> None:
    solver = MinkIK(MODEL, options=IKOptions(damping=1e-3, restarts=1, max_iterations=50))
    result = solver.solve(IKTarget((1.5, 0.0, 0.2)), START)
    assert not result.converged
    assert result.attempts == 2
    assert result.position_error > 1.0
    assert solver.chain.within_limits(result.q)


def test_wrapper_satisfies_the_solver_protocol_and_defaults() -> None:
    solver: IKSolver = SOLVER
    assert solver.chain.joint_names == so101_chain().joint_names
    assert SOLVER.options is MINK_OPTIONS
    assert QP_SOLVER == "daqp"
    first = SOLVER.solve(IKTarget((0.2, -0.1, 0.1)), START)
    second = SOLVER.solve(IKTarget((0.2, -0.1, 0.1)), START)
    np.testing.assert_array_equal(first.q, second.q)


def test_missing_mink_extra_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "benchtop_sim.ik_mink")
    monkeypatch.setitem(sys.modules, "mink", None)  # makes `import mink` fail as if it were not installed
    with pytest.raises(
        ImportError, match=r"optional mink extra.*uv sync --all-packages --all-groups.*DampedLeastSquaresIK"
    ):
        importlib.import_module("benchtop_sim.ik_mink")


def test_a_converged_iterate_beats_a_near_miss_with_lower_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression (S17 review): within an attempt the lowest-cost iterate used to beat a converged one."""
    solver = MinkIK(MODEL, options=IKOptions(damping=1e-3, restarts=0))
    scripted = iter([(1.0e-4, 0.0, 1.001e-3), (1.1e-4, 1e-4, 5e-4)])  # near miss first, then converged
    monkeypatch.setattr(solver, "_errors", lambda target, q: next(scripted))
    result = solver.solve(IKTarget.from_pose(so101_chain().fk(START)), START)
    assert result.converged
    assert result.iterations == 1
    assert result.orientation_error == 5e-4
