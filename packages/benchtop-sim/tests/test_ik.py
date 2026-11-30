# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Damped-least-squares IK: FK∘IK round trips, the S17 acceptance numbers, limits and failure paths."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from benchtop_sim.geometry import FloatArray, rotation_angle
from benchtop_sim.ik import (
    AxisAlignment,
    DampedLeastSquaresIK,
    IKOptions,
    IKResult,
    IKSolver,
    IKTarget,
    RestartingSolver,
    orientation_residual,
)
from benchtop_sim.kinematics import APPROACH_AXIS, arm_radians, so101_chain
from benchtop_sim.reachability import sample_reachable_targets
from benchtop_sim.so101 import HOME

if TYPE_CHECKING:
    from benchtop_sim.kinematics import KinematicChain

deterministic = settings(derandomize=True, max_examples=150, deadline=None)

CHAIN = so101_chain()
SOLVER = DampedLeastSquaresIK(CHAIN)
START = arm_radians(HOME)


def _target(kind: str, position: FloatArray, rotation: FloatArray) -> IKTarget:
    if kind == "position":
        return IKTarget(position)
    if kind == "axis":
        return IKTarget(position, align=AxisAlignment(APPROACH_AXIS, rotation @ np.array(APPROACH_AXIS)))
    return IKTarget(position, rotation=rotation)


def _reached(chain: KinematicChain, target: IKTarget, result: IKResult) -> tuple[float, float]:
    """Errors recomputed from scratch with the chain's FK, independent of what the solver reports."""
    pose = chain.fk(result.q)
    position_error = float(np.linalg.norm(pose.position - target.position))
    if target.rotation is not None:
        return position_error, rotation_angle(pose.rotation, target.rotation)
    if target.align is not None:
        cosine = float(np.clip((pose.rotation @ target.align.axis) @ target.align.direction, -1.0, 1.0))
        return position_error, math.acos(cosine)
    return position_error, 0.0


joint_fractions = st.lists(st.floats(0.0, 1.0), min_size=5, max_size=5)


@deterministic
@given(fractions=joint_fractions, kind=st.sampled_from(["position", "axis", "pose"]))
def test_fk_of_ik_of_fk_returns_to_the_target(fractions: list[float], kind: str) -> None:
    q = CHAIN.lower + np.array(fractions) * (CHAIN.upper - CHAIN.lower)
    pose = CHAIN.fk(q)
    assume(pose.position[2] >= 0.0)  # reachable targets: the tool above the table top
    target = _target(kind, pose.position, pose.rotation)
    result = SOLVER.solve(target, START)
    assert CHAIN.within_limits(result.q)
    position_error, orientation_error = _reached(CHAIN, target, result)
    assert position_error == pytest.approx(result.position_error, abs=1e-12)
    assert orientation_error == pytest.approx(result.orientation_error, abs=1e-6)
    if result.converged:
        assert position_error <= SOLVER.options.position_tolerance
        assert kind == "position" or orientation_error <= SOLVER.options.orientation_tolerance
    if kind == "position":
        assert result.converged  # three equations, five joints: always solvable for a reachable point
    # Orientation targets whose only solutions sit on several joint limits at once (Hypothesis likes such
    # corners) can end in a local minimum: the contract there is an honest `converged=False` with the
    # reached errors, which the assertions above check. The acceptance test below measures how often.


@pytest.mark.parametrize("kind", ["position", "axis", "pose"])
def test_acceptance_median_error_under_5_mm_on_200_reachable_targets(kind: str) -> None:
    targets = sample_reachable_targets(CHAIN, 200, np.random.default_rng(2026))
    results = [
        SOLVER.solve(_target(kind, position, rotation), START)
        for position, rotation in zip(targets.positions, targets.rotations, strict=True)
    ]
    errors = np.array([result.position_error for result in results])
    assert float(np.mean([result.converged for result in results])) >= 0.95
    assert float(np.median(errors)) < 0.005  # S17 acceptance
    assert float(np.mean(errors < 0.01)) >= 0.95  # the P1 grading bar: at least 95 % within 1 cm
    assert float(np.median(errors)) < 1e-4  # what the solver actually achieves: sub-0.1 mm


def test_starting_at_the_solution_takes_no_steps() -> None:
    q = np.radians([15.0, -30.0, 45.0, 20.0, -10.0])
    result = SOLVER.solve(IKTarget.from_pose(CHAIN.fk(q)), q)
    assert result.converged
    assert result.iterations == 0
    assert result.attempts == 1
    np.testing.assert_array_equal(result.q, q)


def test_a_nearby_target_gives_a_nearby_solution() -> None:
    q = np.radians([15.0, -30.0, 45.0, 20.0, -10.0])
    pose = CHAIN.fk(q)
    result = SOLVER.solve(IKTarget(pose.position + np.array([0.005, 0.0, -0.005])), q)
    assert result.converged
    assert float(np.max(np.abs(result.q - q))) < math.radians(5.0)


def test_solving_is_deterministic() -> None:
    target = IKTarget((0.0, 0.3, 0.05), align=AxisAlignment(APPROACH_AXIS, (0.0, 0.0, -1.0)))
    first, second = SOLVER.solve(target, START), SOLVER.solve(target, START)
    np.testing.assert_array_equal(first.q, second.q)
    assert (first.iterations, first.attempts) == (second.iterations, second.attempts)


def test_unreachable_target_reports_the_closest_configuration() -> None:
    solver = DampedLeastSquaresIK(CHAIN, IKOptions(restarts=3))
    result = solver.solve(IKTarget((2.0, 0.0, 0.2)), START)
    assert not result.converged
    assert result.attempts == 4
    assert CHAIN.within_limits(result.q)
    reach = float(np.linalg.norm(CHAIN.fk(result.q).position - CHAIN.base_position))
    assert result.position_error == pytest.approx(
        float(np.linalg.norm(np.array([2.0, 0.0, 0.2]) - CHAIN.fk(result.q).position))
    )
    assert reach > 0.4  # stretched out towards the target
    assert result.position_error > 1.5


def test_top_down_grasp_high_above_the_table_hits_the_wrist_limit() -> None:
    """A real property of the SO-101: pointing straight down is only reachable close to the table."""
    down = AxisAlignment(APPROACH_AXIS, (0.0, 0.0, -1.0))
    low = SOLVER.solve(IKTarget((0.25, 0.0, 0.05), align=down), START)
    high = SOLVER.solve(IKTarget((0.25, 0.0, 0.10), align=down), START)
    assert low.converged
    assert not high.converged
    assert high.q[3] == pytest.approx(CHAIN.upper[3])  # wrist_flex pinned at its limit


def test_solutions_stay_inside_limits_when_the_target_needs_more() -> None:
    q = CHAIN.upper - 1e-3
    pose = CHAIN.fk(q)
    result = DampedLeastSquaresIK(CHAIN, IKOptions(restarts=0)).solve(
        IKTarget(pose.position + np.array([0.0, 0.0, 0.05])), q
    )
    assert CHAIN.within_limits(result.q, tolerance=0.0)


def test_restarts_zero_makes_one_attempt_and_start_none_uses_mid_range() -> None:
    solver = DampedLeastSquaresIK(CHAIN, IKOptions(restarts=0, max_iterations=1))
    result = solver.solve(IKTarget((0.2, 0.1, 0.1)))
    assert result.attempts == 1
    assert result.iterations == 1
    mid = (CHAIN.lower + CHAIN.upper) / 2
    assert float(np.max(np.abs(result.q - mid))) <= solver.options.max_step + 1e-12


def test_result_is_read_only_and_converts_to_a_lerobot_action() -> None:
    result = SOLVER.solve(IKTarget(CHAIN.fk(START).position), START)
    with pytest.raises(ValueError, match="read-only"):
        result.q[0] = 0.0
    action = result.lerobot(gripper=80.0)
    assert action.shape == (6,)
    np.testing.assert_allclose(action[:5], np.degrees(result.q))
    assert action[5] == 80.0


def test_solvers_satisfy_the_protocol() -> None:
    solver: IKSolver = SOLVER
    assert solver.chain is CHAIN
    with pytest.raises(TypeError, match="abstract"):
        RestartingSolver(CHAIN)  # type: ignore[abstract]


class _ScriptedSolver(RestartingSolver):
    """Returns pre-set attempt outcomes, to test how `solve` picks among attempts."""

    def __init__(self, outcomes: list[tuple[float, float, float]]) -> None:
        super().__init__(CHAIN, IKOptions(restarts=len(outcomes) - 1))
        self.outcomes = outcomes

    def _attempt(self, target: IKTarget, start: FloatArray) -> tuple[FloatArray, float, float, float, int]:
        cost, position_error, orientation_error = self.outcomes.pop(0)
        return start, cost, position_error, orientation_error, 1


def test_a_converged_attempt_beats_an_earlier_near_miss_with_lower_cost() -> None:
    """Regression (S17 review): the best-cost attempt used to win even when a later attempt converged."""
    near_miss = (1.001e-4, 0.0, 1.001e-3)  # orientation just over tolerance, weighted cost 1.0e-4
    converged = (1.1e-4, 1e-4, 5e-4)  # both within tolerance, weighted cost 1.1e-4
    result = _ScriptedSolver([near_miss, converged, near_miss]).solve(IKTarget.from_pose(CHAIN.fk(START)))
    assert result.converged
    assert result.attempts == 2
    assert result.orientation_error == 5e-4
    unconverged = _ScriptedSolver([(3e-3, 3e-3, 0.0), (2e-3, 2e-3, 0.0)]).solve(IKTarget((0.2, 0.0, 0.1)))
    assert not unconverged.converged
    assert unconverged.position_error == 2e-3  # without a converged attempt the lowest cost wins


def test_start_is_validated() -> None:
    with pytest.raises(ValueError, match="needs 5 joint angles"):
        SOLVER.solve(IKTarget((0.2, 0.0, 0.1)), np.zeros(6))


# --- targets, options and residuals ----------------------------------------------------------------


def test_target_kinds_and_normalisation() -> None:
    assert IKTarget((0.1, 0.0, 0.1)).kind == "position"
    align = AxisAlignment((2.0, 0.0, 0.0), (0.0, 0.0, -3.0))
    np.testing.assert_allclose(align.axis, (1.0, 0.0, 0.0))
    np.testing.assert_allclose(align.direction, (0.0, 0.0, -1.0))
    assert IKTarget((0.1, 0.0, 0.1), align=align).kind == "axis"
    assert IKTarget.from_pose(CHAIN.fk(START)).kind == "pose"


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: IKTarget((0.1, 0.0)), "three finite numbers"),
        (lambda: IKTarget((0.1, math.nan, 0.0)), "three finite numbers"),
        (lambda: AxisAlignment((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), "zero vector"),
        (lambda: IKTarget((0.1, 0.0, 0.1), rotation=2.0 * np.eye(3)), "orthonormal"),
        (
            lambda: IKTarget(
                (0.1, 0.0, 0.1), rotation=np.eye(3), align=AxisAlignment((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            ),
            "not both",
        ),
    ],
)
def test_invalid_targets_are_refused(build: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build()  # type: ignore[operator]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_iterations", 0),
        ("restarts", -1),
        ("position_tolerance", 0.0),
        ("orientation_tolerance", -1.0),
        ("orientation_weight", math.inf),
        ("damping", math.nan),
        ("max_step", 0.0),
    ],
)
def test_invalid_options_are_refused(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"`{field}`"):
        IKOptions(**{field: value})  # type: ignore[arg-type]


def test_axis_residual_handles_aligned_and_opposite_axes() -> None:
    up = IKTarget((0.0, 0.0, 0.0), align=AxisAlignment((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)))
    residual, projector = orientation_residual(up, np.eye(3))
    np.testing.assert_array_equal(residual, np.zeros(3))
    assert projector is not None
    np.testing.assert_allclose(projector @ np.array([0.0, 0.0, 1.0]), np.zeros(3))
    down = IKTarget((0.0, 0.0, 0.0), align=AxisAlignment((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)))
    residual, _ = orientation_residual(down, np.eye(3))
    assert float(np.linalg.norm(residual)) == pytest.approx(math.pi)
    assert abs(float(residual[2])) < 1e-12  # the rotation axis is perpendicular to the tool axis
    sideways = IKTarget((0.0, 0.0, 0.0), align=AxisAlignment((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)))
    assert float(np.linalg.norm(orientation_residual(sideways, np.eye(3))[0])) == pytest.approx(math.pi)


def test_position_targets_have_no_orientation_residual() -> None:
    residual, projector = orientation_residual(IKTarget((0.0, 0.0, 0.0)), np.eye(3))
    np.testing.assert_array_equal(residual, np.zeros(3))
    assert projector is None
