# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""IK speed benchmark: both solvers on 200 reachable targets of each kind (slow: about 15 s).

Run it with `uv run pytest packages/benchtop-sim/tests/test_ik_benchmark.py -m slow -s` to see the table. The
budgets are generous (CI runners are slower and noisier than a laptop); the printed numbers are the record.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchtop_sim import SceneSpec
from benchtop_sim.ik import AxisAlignment, DampedLeastSquaresIK, IKTarget
from benchtop_sim.ik_mink import MinkIK
from benchtop_sim.kinematics import APPROACH_AXIS, arm_radians, so101_chain
from benchtop_sim.reachability import sample_reachable_targets
from benchtop_sim.so101 import HOME

if TYPE_CHECKING:
    from benchtop_sim.ik import IKSolver

pytestmark = pytest.mark.slow

MEDIAN_BUDGET_S = 0.1  # per solve: a gross-regression ceiling; measured 1.2 to 6.3 ms on a laptop core
TARGETS = 200


def _solvers() -> dict[str, IKSolver]:
    return {"dls": DampedLeastSquaresIK(so101_chain()), "mink": MinkIK(SceneSpec().build())}


@pytest.mark.parametrize("solver_name", ["dls", "mink"])
@pytest.mark.parametrize("kind", ["position", "axis", "pose"])
def test_ik_speed_and_accuracy(solver_name: str, kind: str) -> None:
    solver = _solvers()[solver_name]
    targets = sample_reachable_targets(solver.chain, TARGETS, np.random.default_rng(31))
    start = arm_radians(HOME)
    seconds, errors, converged = [], [], []
    for position, rotation in zip(targets.positions, targets.rotations, strict=True):
        if kind == "position":
            target = IKTarget(position)
        elif kind == "axis":
            target = IKTarget(
                position, align=AxisAlignment(APPROACH_AXIS, rotation @ np.array(APPROACH_AXIS))
            )
        else:
            target = IKTarget(position, rotation=rotation)
        began = time.perf_counter()
        result = solver.solve(target, start)
        seconds.append(time.perf_counter() - began)
        errors.append(result.position_error)
        converged.append(result.converged)
    median_ms = 1000 * float(np.median(seconds))
    p95_ms = 1000 * float(np.percentile(seconds, 95))
    median_mm = 1000 * float(np.median(errors))
    within = float(np.mean(np.array(errors) < 0.01))
    print(
        f"\n{solver_name:>4} {kind:<8} median {median_ms:6.2f} ms  p95 {p95_ms:6.1f} ms  "
        f"median error {median_mm:.4f} mm  within 1 cm {100 * within:5.1f} %  "
        f"converged {100 * float(np.mean(converged)):5.1f} %"
    )
    assert float(np.median(seconds)) < MEDIAN_BUDGET_S
    assert median_mm < 5.0
    assert within >= 0.95
