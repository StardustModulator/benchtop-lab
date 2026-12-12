# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P8's `sim_grade_nominal`: the twin's policy graded on all of P4's `nominal` suite (ADR-065 §6).

Accepted: a `benchtop grade` result of P4's rubric in which policy `act_vision` is a LeRobot checkpoint (with
its weights' SHA-256, not the scripted `expert`) graded on P4's unperturbed exam suite `nominal` with all of
its episodes, and that passes the grader's own file checks (`benchtop_grade.verify.static_findings`: the
exam seeds of P4's salt, the seed list hash, the recorded criteria). What a file cannot show is which data the
checkpoint learnt from: an instructor confirms that, and the weights, with `benchtop grade --verify`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_lab.checkers import Measured
from benchtop_lab.checkers._p8_files import SIM_GRADE, first_error, read_text

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.models import Results, SuiteResult

__all__ = ["NOMINAL_EPISODES", "SIM_POLICY", "SIM_PROJECT", "SIM_SUITE", "measure_sim_grade"]

SIM_PROJECT: Final = "p4_seeing_is_believing"
SIM_POLICY: Final = "act_vision"
SIM_SUITE: Final = "nominal"
NOMINAL_EPISODES: Final = 100
"""Episodes of P4's `nominal` suite (its rubric's count; a test keeps them in step)."""
_COMMAND: Final = (
    f"uv run benchtop grade ../{SIM_PROJECT} --policy {SIM_POLICY}=<checkpoint> --suites {SIM_SUITE} "
    "--out outputs/sim-grade"
)


def _nominal(results: Results) -> SuiteResult | str:  # noqa: PLR0911  (one return per reason)
    """The checkpoint's full nominal suite, or what makes the result not the twin's nominal grade."""
    if results.project != SIM_PROJECT:
        return f"`{SIM_GRADE}` grades `{results.project}`, not P4 (`{SIM_PROJECT}`)"
    record = results.policy(SIM_POLICY)
    if record is None:
        return f"`{SIM_GRADE}` has no policy `{SIM_POLICY}`"
    if record.kind != "lerobot_checkpoint" or record.checkpoint_sha256 is None or record.ref == "expert":
        return f"`{SIM_POLICY}` in `{SIM_GRADE}` is not a trained checkpoint with its weights' hash (expert?)"
    suite = record.suite(SIM_SUITE)
    if suite is None:
        return f"`{SIM_GRADE}` has no `{SIM_SUITE}` suite for `{SIM_POLICY}`"
    if suite.split != "exam" or suite.perturbation is not None:
        return f"the `{SIM_SUITE}` suite in `{SIM_GRADE}` is not P4's unperturbed exam suite"
    if suite.n != NOMINAL_EPISODES:
        return (
            f"the `{SIM_SUITE}` suite in `{SIM_GRADE}` ran {suite.n} episodes, not its {NOMINAL_EPISODES} "
            "(a practice run with --episodes)"
        )
    return suite


def _mismatch(results: Results, project: Path) -> str:
    """The grader's first `mismatch` finding on the result, against P4's rubric next to P8, or ""."""
    from benchtop_grade.documents import load_rubric  # noqa: PLC0415
    from benchtop_grade.verify import static_findings  # noqa: PLC0415

    path = project.parent / SIM_PROJECT / "rubric.yaml"
    findings = static_findings(results, load_rubric(path), path)
    return next((finding.message for finding in findings if finding.kind == "mismatch"), "")


def measure_sim_grade(project: Path, hand_in: Path) -> Measured:
    """Measure `sim_grade_nominal` (see the module docstring).

    Args:
        project: P8's project folder; P4's rubric is read from the folder next to it.
        hand_in: The hand-in folder.
    """
    from benchtop_grade.models import Results  # noqa: PLC0415

    check = "sim_grade_nominal"
    try:
        results = Results.model_validate_json(read_text(hand_in, SIM_GRADE))
    except FileNotFoundError:
        return Measured(check, None, f"no `{SIM_GRADE}`: grade the twin's policy with `{_COMMAND}`")
    except (OSError, ValueError) as error:
        return Measured(
            check,
            None,
            f"`{SIM_GRADE}` is not a usable `benchtop grade` result ({first_error(error)}); run `{_COMMAND}`",
        )
    suite = _nominal(results)
    if isinstance(suite, str):
        return Measured(check, 0.0, f"{suite}; run `{_COMMAND}`")
    mismatch = _mismatch(results, project)
    if mismatch:
        return Measured(check, 0.0, f"`{SIM_GRADE}` does not stand: {mismatch}; run `{_COMMAND}`")
    detail = (
        f"the twin's checkpoint on P4's {SIM_SUITE} suite: {suite.successes} of {suite.n} "
        f"({suite.rate:.0%}, 95% interval {suite.lb95:.2f}–{suite.ub95:.2f})"
    )
    return Measured(check, 1.0, detail)
