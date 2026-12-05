# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's kinematics checker: measure a learner's `fk()` and `ik()` against MuJoCo (PLAN §5.3, ADR-054).

P1's three checks are properties of functions, so this checker *runs* the learner's code, unlike the
file-reading checkers in `CHECKERS` (which serve checks-only rubrics and must be safe on untrusted hand-ins).
It is not registered there: P1's rubric grades a policy, so `benchtop grade` reads the `checks.json` this
checker writes, and an instructor re-runs the checker on a hand-in to confirm it.

The protocol is the one P1's thresholds were calibrated on (`tools/calibrate_kinematics.py`, ADR-047), with
the same seeds, so a learner's numbers are directly comparable with the calibration record:

- `fk_max_error_mm`: the largest distance between the learner's `fk(q_deg)` and MuJoCo's tool-centre point
  over 1,000 configurations drawn uniformly inside the joint limits (seed 38).
- `ik_median_error_mm` and `ik_within_1cm`: the distance from the tool-centre point MuJoCo computes for the
  learner's `ik(target_m, start_deg)` answer to each of 200 reachable targets (the tool-centre point of
  random configurations inside the limits, seed 39), every solve started from the home pose. An answer that
  raises, is not five finite angles or leaves the joint limits counts as a miss.
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import mujoco
import numpy as np
import numpy.typing as npt
from rich.markup import escape

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import CheckCriterion
from benchtop_grade.scoring import Submission, evaluate_criterion
from benchtop_grade.submission import write_checks
from benchtop_lab.checkers import Measured, Measurement
from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.doctor.report import is_unicode
from benchtop_lab.grade.present import print_criteria, print_measurement
from benchtop_sim.kinematics import TCP_SITE, KinematicChain
from benchtop_sim.so101 import ARM_JOINTS, HOME, so101_model_path

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from rich.console import Console

    from benchtop_grade.models import CriterionResult, Rubric

__all__ = [
    "FK_CONFIGURATIONS",
    "FK_SEED",
    "HOME_DEG",
    "IK_SEED",
    "IK_TARGETS",
    "CheckProtocol",
    "Learner",
    "check_criteria",
    "load_learner",
    "main",
    "measure",
    "measure_fk",
    "measure_ik",
]

FloatArray = npt.NDArray[np.float64]

FK_CONFIGURATIONS: Final = 1_000
"""Configurations `fk()` is compared with MuJoCo on."""
IK_TARGETS: Final = 200
"""Reachable targets `ik()` solves."""
FK_SEED: Final = 38
"""Seed of the FK configurations: the calibration's (`tools/calibrate_kinematics.py`)."""
IK_SEED: Final = 39
"""Seed of the configurations whose tool-centre points are the IK targets: the calibration's seed + 1."""
HOME_DEG: Final[tuple[float, ...]] = HOME[:5]
"""Every IK solve starts here: the SO-101's home pose, degrees."""
ONE_CM_MM: Final = 10.0
LIMIT_SLACK_DEG: Final = 1e-6
"""How far outside a joint limit an IK answer may be before it counts as a miss (float rounding)."""


class FK(Protocol):
    """The learner's forward kinematics: five angles in degrees → TCP position in metres, `(3,)`."""

    def __call__(self, q_deg: FloatArray, /) -> object: ...  # pragma: no cover


class IK(Protocol):
    """The learner's inverse kinematics: a target in metres and five start angles → five angles in degrees."""

    def __call__(self, target_m: FloatArray, start_deg: FloatArray, /) -> object: ...  # pragma: no cover


@dataclass(frozen=True)
class Learner:
    """The learner's two functions, and where they were imported from.

    Attributes:
        fk: `p1.kinematics.fk`.
        ik: `p1.ik.ik`.
        origin: The folder the package was imported from, for messages.
    """

    fk: FK
    ik: IK
    origin: str


@dataclass(frozen=True)
class CheckProtocol:
    """The configurations and targets the checks use (degrees and metres).

    Attributes:
        configurations_deg: `(n, 5)` arm configurations for the FK check.
        targets_m: `(m, 3)` reachable tool-centre-point targets for the IK check.
        start_deg: `(5,)` start of every IK solve.
    """

    configurations_deg: FloatArray
    targets_m: FloatArray
    start_deg: FloatArray

    @classmethod
    def standard(cls, fk_count: int = FK_CONFIGURATIONS, ik_count: int = IK_TARGETS) -> CheckProtocol:
        """The graded protocol (smaller counts are for tests; the grade's checks use the defaults)."""
        chain = KinematicChain.from_model(_model())
        configurations = chain.random_configurations(np.random.default_rng(FK_SEED), fk_count)
        targets, _ = chain.fk_batch(chain.random_configurations(np.random.default_rng(IK_SEED), ik_count))
        return cls(
            configurations_deg=np.degrees(configurations),
            targets_m=np.asarray(targets, dtype=np.float64),
            start_deg=np.asarray(HOME_DEG, dtype=np.float64),
        )


def _model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(so101_model_path()))


@dataclass
class _MuJoCo:
    """MuJoCo's own forward kinematics of the arm: the reference every answer is measured against."""

    model: mujoco.MjModel = field(default_factory=_model)
    lower_deg: FloatArray = field(init=False)
    upper_deg: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(name) for name in ARM_JOINTS]
        self.addresses = [int(joint.qposadr[0]) for joint in joints]
        self.lower_deg = np.degrees([float(joint.range[0]) for joint in joints])
        self.upper_deg = np.degrees([float(joint.range[1]) for joint in joints])
        self.site = self.model.site(TCP_SITE).id

    def tcp(self, q_deg: FloatArray) -> FloatArray:
        self.data.qpos[self.addresses] = np.radians(q_deg)
        mujoco.mj_kinematics(self.model, self.data)
        return np.array(self.data.site_xpos[self.site], dtype=np.float64)


def _vector(value: object, size: int) -> FloatArray | None:
    """`value` as `size` finite floats, or `None` when it is not that (wrong shape, NaN, not numbers)."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.size != size or array.ndim > 2 or not np.all(np.isfinite(array)):  # noqa: PLR2004
        return None
    return array.reshape(size)


def _call(function: Callable[..., object], *args: FloatArray) -> tuple[object, str | None]:
    """Call learner code on copies of the inputs: its answer, or one line describing what it raised."""
    try:
        return function(*(arg.copy() for arg in args)), None
    except Exception as error:  # noqa: BLE001 - any error in learner code is a measured failure
        return None, f"{type(error).__name__}: {error}".rstrip(": ")


def _mm(value: float) -> str:
    return f"{value:.2g}" if value < 0.01 else f"{value:.3g}"  # noqa: PLR2004 - 2.5e-13, but 0.0423


def measure_fk(fk: FK, protocol: CheckProtocol, *, reference: _MuJoCo | None = None) -> Measured:
    """Measure `fk_max_error_mm`: the learner's FK against MuJoCo on every configuration.

    Args:
        fk: The learner's `fk(q_deg)`.
        protocol: The configurations.
        reference: MuJoCo's kinematics (built when omitted).

    Returns:
        The largest error in millimetres, or no value with the first configuration that failed and why.
    """
    mujoco_fk = reference or _MuJoCo()
    count = len(protocol.configurations_deg)
    errors = np.empty(count)
    for i, q in enumerate(protocol.configurations_deg):
        answer, error = _call(fk, q)
        position = None if error else _vector(answer, 3)
        if position is None:
            got = error or f"returned {answer!r:.80}, not three finite numbers (metres)"
            return Measured(
                "fk_max_error_mm",
                None,
                f"fk() failed on configuration {i + 1} of {count:,} ({_degrees(q)}): {got}. "
                "Fix it, then rerun the checker.",
            )
        errors[i] = float(np.linalg.norm(position - mujoco_fk.tcp(q))) * 1000.0
    worst = int(np.argmax(errors))
    return Measured(
        "fk_max_error_mm",
        float(errors[worst]),
        f"largest of {count:,} configurations against MuJoCo (median {_mm(float(np.median(errors)))} mm; "
        f"worst at {_degrees(protocol.configurations_deg[worst])})",
    )


def _degrees(q: FloatArray) -> str:
    return "(" + ", ".join(f"{value:.1f}" for value in q) + ") degrees"


def measure_ik(
    ik: IK, protocol: CheckProtocol, *, reference: _MuJoCo | None = None
) -> tuple[Measured, Measured]:
    """Measure `ik_median_error_mm` and `ik_within_1cm` on every target, each solve from the start pose.

    The error of an answer is measured with MuJoCo's FK, not the learner's, so a wrong `fk()` cannot hide a
    wrong `ik()`. An answer that raises, is not five finite angles or leaves the joint limits is a miss.

    Args:
        ik: The learner's `ik(target_m, start_deg)`.
        protocol: The targets and the start pose.
        reference: MuJoCo's kinematics (built when omitted).

    Returns:
        `(median, within_1cm)`. The median has no value when more than half of the solves missed that way;
        neither has a value when every solve did.
    """
    mujoco_fk = reference or _MuJoCo()
    count = len(protocol.targets_m)
    errors = np.full(count, math.inf)
    raised: list[str] = []
    malformed = outside = 0
    for i, target in enumerate(protocol.targets_m):
        answer, error = _call(ik, target, protocol.start_deg)
        if error is not None:
            raised.append(error)
            continue
        q = _vector(answer, 5)
        if q is None:
            malformed += 1
            continue
        if np.any(q < mujoco_fk.lower_deg - LIMIT_SLACK_DEG) or np.any(
            q > mujoco_fk.upper_deg + LIMIT_SLACK_DEG
        ):
            outside += 1
            continue
        errors[i] = float(np.linalg.norm(mujoco_fk.tcp(q) - target)) * 1000.0
    within = int(np.sum(errors <= ONE_CM_MM))
    misses = _misses(len(raised), malformed, outside, raised[0] if raised else None)
    if within == 0 and len(raised) + malformed + outside == count:
        detail = f"every one of {count} solves missed: {misses}. Fix ik(), then rerun the checker."
        return Measured("ik_median_error_mm", None, detail), Measured("ik_within_1cm", None, detail)
    source = f"{count} reachable targets, each solved from the home pose and checked with MuJoCo's FK"
    suffix = f"; {misses}" if misses else ""
    median = float(np.median(errors))
    if math.isfinite(median):
        median_measured = Measured("ik_median_error_mm", median, f"{source}{suffix}")
    else:
        median_measured = Measured(
            "ik_median_error_mm", None, f"more than half of the {count} solves missed: {misses}"
        )
    share = within / count
    return median_measured, Measured("ik_within_1cm", share, f"{within} of {count} within 1 cm{suffix}")


def _misses(raised: int, malformed: int, outside: int, first: str | None) -> str:
    parts = []
    if raised:
        parts.append(f"{raised} raised an error (the first: {first})")
    if malformed:
        parts.append(f"{malformed} did not return five finite angles in degrees")
    if outside:
        parts.append(f"{outside} returned angles outside the joint limits")
    return ", ".join(parts)


def measure(learner: Learner, protocol: CheckProtocol | None = None) -> Measurement:
    """Measure all three P1 checks, in the rubric's order.

    Args:
        learner: The learner's functions.
        protocol: The configurations and targets; the graded protocol when omitted.

    Returns:
        The measurement, ready for `write_checks(measurement.values, ...)`.
    """
    chosen = protocol or CheckProtocol.standard()
    reference = _MuJoCo()
    fk = measure_fk(learner.fk, chosen, reference=reference)
    median, within = measure_ik(learner.ik, chosen, reference=reference)
    return Measurement((fk, median, within))


def load_learner(package_dir: Path, package: str = "p1") -> Learner:
    """Import `fk` from `<package>.kinematics` and `ik` from `<package>.ik` inside `package_dir`.

    Args:
        package_dir: The folder that holds the package (`starter`, for `starter/p1/`).
        package: The package's name.

    Returns:
        The learner's two functions.

    Raises:
        BenchtopError: If the folder or a module is missing, the import fails, or a function is not there.
    """
    folder = package_dir.resolve()
    rerun = f"PYTHONPATH={package_dir} uv run python tools/check_kinematics.py"
    if not (folder / package / "__init__.py").is_file():
        raise BenchtopError(
            f"There is no package {package!r} in {package_dir}.",
            cause=f"The checker looks for {package_dir}/{package}/__init__.py, P1's starter package.",
            fix=f"Run it from projects/p1_kinematics, or pass --package-dir DIR (DIR/{package}/).",
        )
    for name in [name for name in sys.modules if name == package or name.startswith(f"{package}.")]:
        del sys.modules[name]  # a package of the same name imported from elsewhere (the solution, in tests)
    sys.path.insert(0, str(folder))
    try:
        functions = []
        for module_name, function in (("kinematics", "fk"), ("ik", "ik")):
            try:
                module = importlib.import_module(f"{package}.{module_name}")
            except Exception as error:
                raise BenchtopError(
                    f"Importing {package}.{module_name} failed: {type(error).__name__}: {error}",
                    cause="The module has a syntax error, or an import inside it fails.",
                    fix=f"Run `uv run python -c 'import {package}.{module_name}'` from {package_dir}, "
                    f"fix what it reports, then: {rerun}",
                ) from error
            found = getattr(module, function, None)
            if not callable(found):
                raise BenchtopError(
                    f"{package}.{module_name} has no function {function}().",
                    cause="It was renamed or deleted; the checker and the grade call it by this name.",
                    fix=f"Restore {function}() in {package_dir}/{package}/{module_name}.py, then: {rerun}",
                )
            functions.append(found)
    finally:
        sys.path.remove(str(folder))
    return Learner(fk=functions[0], ik=functions[1], origin=str(package_dir))


def check_criteria(rubric: Rubric, measurement: Measurement) -> list[CriterionResult]:
    """Evaluate the rubric's `check` criteria on a measurement, exactly as the grade will.

    Args:
        rubric: P1's rubric.
        measurement: What the checker measured.

    Returns:
        One result per `check` criterion, in the rubric's order.
    """
    submission = Submission(checks=measurement.values, check_notes=measurement.notes)
    return [
        evaluate_criterion(level, criterion, rubric, [], submission)
        for level, criterion in rubric.grades.by_level()
        if isinstance(criterion, CheckCriterion)
    ]


def main(project: Path, argv: Sequence[str] | None = None, *, console: Console | None = None) -> int:
    """Measure a learner's `fk()` and `ik()`, show them against the rubric and write `checks.json`.

    `projects/p1_kinematics/tools/check_kinematics.py` calls this with its project folder.

    Args:
        project: P1's project folder (it holds `rubric.yaml`; paths in `argv` are relative to the
            working directory).
        argv: Command-line arguments (`--package-dir`, `--out`); `sys.argv[1:]` when omitted.
        console: Where to print; a themed console honouring `NO_COLOR` when omitted.

    Returns:
        0 when every check has a value, 1 when one could not be measured or the package does not load.
    """
    parser = argparse.ArgumentParser(
        prog="tools/check_kinematics.py",
        description="Measure your P1 fk() and ik() against MuJoCo and write checks.json.",
    )
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=Path("starter"),
        help="the folder that holds your package p1/ (default: starter)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("checks.json"),
        help="where to write the values (default: checks.json)",
    )
    args = parser.parse_args(argv)
    out = console or make_console()
    rubric = load_rubric(project / "rubric.yaml")
    try:
        learner = load_learner(args.package_dir)
    except BenchtopError as error:
        glyph = STATUS_GLYPHS["error"] if is_unicode(out) else "x"
        out.print(f"[error]{glyph} {escape(error.what)}[/error]")
        out.print(f"[muted]Likely cause:[/muted] {escape(error.cause)}")
        out.print(f"[muted]Next step:[/muted]    {escape(error.fix)}")
        return 1
    out.print(f"[accent]P1 kinematics checker[/accent] · {escape(learner.origin)}/p1 against MuJoCo")
    out.print(
        f"[muted]fk() on {FK_CONFIGURATIONS:,} configurations, ik() on {IK_TARGETS} targets from the home "
        "pose; this takes a few seconds to a minute.[/muted]"
    )
    with out.status("Measuring\N{HORIZONTAL ELLIPSIS}") if out.is_terminal else nullcontext():
        measurement = measure(learner)
    print_measurement(out, measurement, rubric)
    print_criteria(out, check_criteria(rubric, measurement), heading="Pass bars for your kinematics")
    write_checks(measurement.values, args.out)
    out.print()
    out.print(f"[muted]Wrote:[/muted] {escape(str(args.out))} ({len(measurement.values)} of 3 checks)")
    if len(measurement.values) < len(measurement.checks):
        out.print(
            "[muted]Next:[/muted]  fix what the table says, then: uv run python tools/check_kinematics.py"
        )
        return 1
    out.print(
        "[muted]Next:[/muted]  PYTHONPATH=starter uv run benchtop grade rubric.yaml -p p1.expert:PickLiftFSM "
        "--out outputs/grade"
    )
    return 0
