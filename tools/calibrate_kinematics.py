# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the reference kinematics P1's thresholds are calibrated against (S38, ADR-047).

    uv run python tools/calibrate_kinematics.py              # writes baselines/calibration/p1-kinematics.json

P1 grades a learner's forward kinematics against MuJoCo on 1,000 random configurations and their inverse
kinematics on 200 targets (PLAN §5.3). This script runs the same protocol on Benchtop Lab's own solutions:
`KinematicChain.fk` (read from the MJCF, like the learner's) against MuJoCo's `site_xpos`, and both
reference IK solvers (`DampedLeastSquaresIK`, `MinkIK`) on 200 reachable position targets (the tool-centre
point of random configurations inside the joint limits), each solve started from the home pose. The record
states every number the thresholds rest on: the worst and typical errors, and how many targets each solver
reached.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import mujoco
import numpy as np
import numpy.typing as npt

from benchtop_sim.ik import DampedLeastSquaresIK, IKOptions, IKSolver, IKTarget
from benchtop_sim.ik_mink import MinkIK
from benchtop_sim.kinematics import TCP_SITE, KinematicChain
from benchtop_sim.so101 import ARM_JOINTS, HOME, so101_model_path

FloatArray = npt.NDArray[np.float64]

RECORD: Final = Path("baselines/calibration/p1-kinematics.json")
FK_CONFIGURATIONS: Final = 1_000
IK_TARGETS: Final = 200
SEED: Final = 38
ONE_CM_MM: Final = 10.0


@dataclass(frozen=True)
class ErrorSummary:
    """Errors over a set of trials, in millimetres.

    Attributes:
        count: Trials.
        median_mm: Median error.
        p95_mm: 95th percentile.
        max_mm: Largest error.
        within_1cm: Fraction of trials with an error of at most 10 mm.
    """

    count: int
    median_mm: float
    p95_mm: float
    max_mm: float
    within_1cm: float


def _significant(value: float) -> float:
    return float(f"{value:.4g}")


def summarise(errors_m: FloatArray) -> ErrorSummary:
    """Summarise errors given in metres.

    Args:
        errors_m: One error per trial, metres (at least one).

    Returns:
        The summary in millimetres, to four significant figures (the reference FK's errors are around
        1e-13 m, which rounding to a fixed decimal would hide).

    Raises:
        ValueError: If `errors_m` is empty or not finite.
    """
    errors = np.asarray(errors_m, dtype=np.float64)
    if errors.size == 0 or not np.all(np.isfinite(errors)):
        raise ValueError(f"need at least one finite error, got {errors.size} values")
    mm = errors * 1000.0
    return ErrorSummary(
        count=int(mm.size),
        median_mm=_significant(float(np.median(mm))),
        p95_mm=_significant(float(np.percentile(mm, 95))),
        max_mm=_significant(float(mm.max())),
        within_1cm=round(float(np.mean(mm <= ONE_CM_MM)), 4),
    )


def arm_configurations(chain: KinematicChain, seed: int, count: int) -> FloatArray:
    """Draw `count` arm configurations uniformly inside the joint limits (radians)."""
    return chain.random_configurations(np.random.default_rng(seed), count)


def fk_errors(model: mujoco.MjModel, chain: KinematicChain, q: FloatArray) -> FloatArray:
    """Distance between the chain's tool-centre point and MuJoCo's for each configuration, metres."""
    data = mujoco.MjData(model)
    addresses = [model.jnt_qposadr[model.joint(name).id] for name in ARM_JOINTS]
    site = model.site(TCP_SITE).id
    positions, _ = chain.fk_batch(q)
    errors = np.empty(len(q))
    for i, row in enumerate(q):
        data.qpos[addresses] = row
        mujoco.mj_kinematics(model, data)
        errors[i] = float(np.linalg.norm(data.site_xpos[site] - positions[i]))
    return errors


def missing_offset_errors(model: mujoco.MjModel, q: FloatArray) -> FloatArray:
    """FK errors of a common learner bug: the wrist body's origin used instead of the tool-centre point."""
    data = mujoco.MjData(model)
    addresses = [model.jnt_qposadr[model.joint(name).id] for name in ARM_JOINTS]
    site = model.site(TCP_SITE)
    body = int(site.bodyid[0])
    errors = np.empty(len(q))
    for i, row in enumerate(q):
        data.qpos[addresses] = row
        mujoco.mj_kinematics(model, data)
        errors[i] = float(np.linalg.norm(data.site_xpos[site.id] - data.xpos[body]))
    return errors


def ik_errors(solver: IKSolver, targets: FloatArray, start: FloatArray) -> tuple[FloatArray, int]:
    """Solve each position target from `start`; return the reached errors (metres) and the converged count."""
    errors = np.empty(len(targets))
    converged = 0
    for i, position in enumerate(targets):
        result = solver.solve(IKTarget(position), start)
        errors[i] = result.position_error
        converged += int(result.converged)
    return errors, converged


def measure(
    seed: int = SEED, fk_count: int = FK_CONFIGURATIONS, ik_count: int = IK_TARGETS
) -> dict[str, object]:
    """Run the P1 protocol on the reference solutions and return the record."""
    model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
    chain = KinematicChain.from_model(model)
    configurations = arm_configurations(chain, seed, fk_count)
    fk = summarise(fk_errors(model, chain, configurations))
    fk_bug = summarise(missing_offset_errors(model, configurations))
    targets, _ = chain.fk_batch(arm_configurations(chain, seed + 1, ik_count))
    start = np.radians(np.asarray(HOME[: chain.dof], dtype=np.float64))
    solvers: dict[str, IKSolver] = {
        "dls": DampedLeastSquaresIK(chain),
        "mink": MinkIK(model),
        # What a learner's first solver typically is: one attempt from the start pose, no restarts.
        "dls_one_attempt": DampedLeastSquaresIK(chain, IKOptions(restarts=0)),
    }
    ik: dict[str, object] = {}
    for name, solver in solvers.items():
        began = time.perf_counter()
        errors, converged = ik_errors(solver, targets, start)
        ik[name] = {
            **asdict(summarise(errors)),
            "converged": converged,
            "seconds": round(time.perf_counter() - began, 2),
        }
    return {
        "version": 1,
        "description": (
            "P1 calibration (S38): Benchtop Lab's reference forward kinematics against MuJoCo, and its two "
            "IK solvers on reachable position targets, with the protocol P1 grades a learner's code by."
        ),
        "command": "uv run python tools/calibrate_kinematics.py",
        "seed": seed,
        "fk": {
            "configurations": fk_count,
            "errors": asdict(fk),
            "bug_missing_tool_offset": asdict(fk_bug),
        },
        "ik": {
            "targets": ik_count,
            "target_kind": "position (tool-centre point of a random configuration inside the joint limits)",
            "start": "home pose",
            "solvers": ik,
        },
        "versions": {"mujoco": mujoco.__version__},
    }


def main(argv: list[str] | None = None) -> int:
    """Measure and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RECORD)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    record = measure(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"fk": record["fk"], "ik": record["ik"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
