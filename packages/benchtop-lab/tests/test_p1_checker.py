# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's kinematics checker: the calibration's protocol, honest numbers, every way learner code fails."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_rubric
from benchtop_lab.checkers import Measured, Measurement, p1_cli
from benchtop_lab.checkers.p1_cli import check_criteria, main
from benchtop_lab.checkers.p1_kinematics import (
    FK_CONFIGURATIONS,
    HOME_DEG,
    IK_TARGETS,
    CheckProtocol,
    Learner,
    load_learner,
    measure,
    measure_fk,
    measure_ik,
)
from benchtop_lab.console import make_console
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import KinematicChain
from benchtop_sim.so101 import so101_model_path

if TYPE_CHECKING:
    import numpy.typing as npt
    from rich.console import Console

    FloatArray = npt.NDArray[np.float64]

REPO = Path(__file__).resolve().parents[3]
PROJECT = REPO / "projects" / "p1_kinematics"
RECORD = REPO / "baselines" / "calibration" / "p1-kinematics.json"
MODEL = mujoco.MjModel.from_xml_path(str(so101_model_path()))
CHAIN = KinematicChain.from_model(MODEL)
SMALL = CheckProtocol.standard(fk_count=40, ik_count=12)


def exact_fk(q_deg: FloatArray) -> FloatArray:
    """Benchtop Lab's own FK, in the learner's units: what a correct fk() returns."""
    return np.asarray(CHAIN.fk(np.radians(q_deg)).position, dtype=np.float64)


def reference_ik(target_m: FloatArray, start_deg: FloatArray) -> FloatArray:
    """The calibrated reference solver, in the learner's units."""
    result = DampedLeastSquaresIK(CHAIN).solve(IKTarget(target_m), np.radians(start_deg))
    return np.degrees(result.q)


def stay_home(target_m: FloatArray, start_deg: FloatArray) -> FloatArray:
    del target_m
    return start_deg


def todo(*args: object) -> FloatArray:
    raise NotImplementedError("TODO 1: complete fk()")


def test_the_protocol_is_the_calibrations() -> None:
    import calibrate_kinematics

    protocol = CheckProtocol.standard()
    assert protocol.configurations_deg.shape == (FK_CONFIGURATIONS, 5)
    assert protocol.targets_m.shape == (IK_TARGETS, 3)
    expected = calibrate_kinematics.arm_configurations(CHAIN, calibrate_kinematics.SEED, FK_CONFIGURATIONS)
    np.testing.assert_array_equal(protocol.configurations_deg, np.degrees(expected))
    targets, _ = CHAIN.fk_batch(
        calibrate_kinematics.arm_configurations(CHAIN, calibrate_kinematics.SEED + 1, IK_TARGETS)
    )
    np.testing.assert_array_equal(protocol.targets_m, targets)
    np.testing.assert_array_equal(protocol.start_deg, HOME_DEG)


@pytest.mark.slow  # the full protocol / a pytest subprocess: over 5 s
def test_the_reference_solutions_reproduce_the_calibration_record() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    measured = measure(Learner(fk=exact_fk, ik=reference_ik, origin="reference"))
    fk, median, within = measured.checks
    assert fk.value is not None
    assert fk.value < 1e-9
    assert median.value == pytest.approx(record["ik"]["solvers"]["dls"]["median_mm"], rel=1e-3)
    assert within.value == record["ik"]["solvers"]["dls"]["within_1cm"]


def test_a_missing_tool_offset_is_measured_at_its_known_size() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    data = mujoco.MjData(MODEL)
    gripper = MODEL.site("gripperframe").bodyid[0]

    def wrist_origin(q_deg: FloatArray) -> FloatArray:
        data.qpos[:5] = np.radians(q_deg)
        mujoco.mj_kinematics(MODEL, data)
        return np.array(data.xpos[gripper])

    result = measure_fk(wrist_origin, SMALL)
    bug = record["fk"]["bug_missing_tool_offset"]["max_mm"]
    assert result.value == pytest.approx(bug, rel=1e-3)
    assert "largest of 40 configurations" in result.detail


@pytest.mark.parametrize(
    ("fk", "says"),
    [
        (todo, "NotImplementedError: TODO 1: complete fk()"),
        (lambda q: np.zeros(4), "not three finite numbers"),
        (lambda q: np.full(3, np.nan), "not three finite numbers"),
        (lambda q: "here", "not three finite numbers"),
        (lambda q: [10**400, 0, 0], "not three finite numbers"),
    ],
    ids=["raises", "wrong-shape", "nan", "not-numbers", "int-too-big-for-a-float"],
)
def test_fk_that_fails_has_no_value_and_says_where(fk: object, says: str) -> None:
    result = measure_fk(fk, SMALL)  # type: ignore[arg-type]
    assert result.value is None
    assert says in result.detail
    assert "configuration 1 of 40" in result.detail
    assert "rerun the checker" in result.detail


def test_fk_accepts_a_column_vector_and_a_list() -> None:
    assert measure_fk(lambda q: exact_fk(q).reshape(3, 1), SMALL).value == pytest.approx(0.0, abs=1e-9)
    assert measure_fk(lambda q: exact_fk(q).tolist(), SMALL).value == pytest.approx(0.0, abs=1e-9)


def test_ik_that_stays_home_is_measured_not_trusted() -> None:
    median, within = measure_ik(stay_home, SMALL)
    assert median.value is not None
    assert median.value > 50.0  # the targets are spread over the workspace
    assert within.value is not None
    assert within.value < 0.5


def test_ik_errors_are_measured_with_mujoco_not_the_learners_fk() -> None:
    # An ik() that is right for a wrong fk() (here: one that forgot the tool offset) misses the real TCP.
    def ik_for_the_wrist(target_m: FloatArray, start_deg: FloatArray) -> FloatArray:
        result = DampedLeastSquaresIK(CHAIN).solve(
            IKTarget(target_m + np.array([0.0, 0.0, 0.0989])), np.radians(start_deg)
        )
        return np.degrees(result.q)

    median, within = measure_ik(ik_for_the_wrist, SMALL)
    assert median.value is not None
    assert median.value > 10.0
    assert within.value is not None
    assert within.value < 1.0


def test_every_ik_answer_failing_gives_no_values() -> None:
    median, within = measure_ik(todo, SMALL)
    assert median.value is None
    assert within.value is None
    assert (
        "every one of 12 solves missed: 12 raised an error (the first: NotImplementedError" in median.detail
    )


def test_answers_outside_the_limits_or_malformed_are_misses() -> None:
    calls = iter(range(100))

    def mixed(target_m: FloatArray, start_deg: FloatArray) -> object:
        n = next(calls)
        if n % 4 == 0:
            return np.full(5, 500.0)  # outside every limit
        if n % 4 == 1:
            return [1.0, 2.0]  # not five angles
        return reference_ik(target_m, start_deg)

    median, within = measure_ik(mixed, SMALL)
    assert within.value == pytest.approx(6 / 12)
    assert "3 did not return five finite angles in degrees" in within.detail
    assert "3 returned angles outside the joint limits" in within.detail
    assert median.value is None  # the median of 12 with 6 misses is infinite
    assert "half or more of the 12 solves missed" in median.detail


def test_a_few_misses_keep_the_median() -> None:
    calls = iter(range(100))

    def mostly(target_m: FloatArray, start_deg: FloatArray) -> FloatArray:
        if next(calls) == 0:
            raise RuntimeError("diverged")
        return reference_ik(target_m, start_deg)

    median, within = measure_ik(mostly, SMALL)
    assert median.value is not None
    assert median.value < 0.1
    assert within.value == pytest.approx(11 / 12)
    assert "1 raised an error (the first: RuntimeError: diverged)" in within.detail


def test_learner_code_gets_copies_it_cannot_corrupt() -> None:
    protocol = CheckProtocol.standard(fk_count=5, ik_count=3)
    before = (protocol.configurations_deg.copy(), protocol.targets_m.copy(), protocol.start_deg.copy())

    def vandal_fk(q_deg: FloatArray) -> FloatArray:
        q_deg[:] = 0.0
        return exact_fk(q_deg)

    def vandal_ik(target_m: FloatArray, start_deg: FloatArray) -> FloatArray:
        target_m[:] = 0.0
        start_deg[:] = 0.0
        return start_deg

    measure(Learner(fk=vandal_fk, ik=vandal_ik, origin="x"), protocol)
    for kept, original in zip(
        (protocol.configurations_deg, protocol.targets_m, protocol.start_deg), before, strict=True
    ):
        np.testing.assert_array_equal(kept, original)


def test_check_criteria_judge_like_the_grade() -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    measurement = measure(Learner(fk=exact_fk, ik=stay_home, origin="x"), SMALL)
    results = check_criteria(rubric, measurement)
    assert [r.criterion.check for r in results] == ["fk_max_error_mm", "ik_median_error_mm", "ik_within_1cm"]  # type: ignore[union-attr]
    assert [r.met for r in results] == [True, False, False]


def _package(root: Path, kinematics: str, ik: str = "def ik(t, s):\n    return s\n") -> Path:
    package = root / "p1"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "kinematics.py").write_text(kinematics, encoding="utf-8")
    (package / "ik.py").write_text(ik, encoding="utf-8")
    return root


def test_load_learner_imports_a_package_from_its_folder(tmp_path: Path) -> None:
    folder = _package(tmp_path / "mine", "def fk(q):\n    return [1.0, 2.0, 3.0]\n")
    learner = load_learner(folder)
    assert learner.fk(np.zeros(5)) == [1.0, 2.0, 3.0]
    assert learner.origin == str(folder)
    other = _package(tmp_path / "other", "def fk(q):\n    return [4.0, 5.0, 6.0]\n")
    assert load_learner(other).fk(np.zeros(5)) == [4.0, 5.0, 6.0]  # not the cached first package


def test_load_learner_explains_a_missing_package(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="There is no package 'p1'") as caught:
        load_learner(tmp_path)
    assert "--package-dir" in caught.value.fix


def test_load_learner_explains_an_import_error(tmp_path: Path) -> None:
    folder = _package(tmp_path, "def fk(q)\n    return q\n")
    with pytest.raises(BenchtopError, match=r"Importing p1\.kinematics failed: SyntaxError") as caught:
        load_learner(folder)
    assert "tools/check_kinematics.py" in caught.value.fix


def test_load_learner_explains_a_missing_function(tmp_path: Path) -> None:
    folder = _package(tmp_path, "def forward(q):\n    return q\n")
    with pytest.raises(BenchtopError, match=r"p1\.kinematics has no function fk\(\)"):
        load_learner(folder)


def _console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return make_console(buffer, env={"NO_COLOR": "1"}), buffer


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run main() on the small protocol: the full one is exercised above."""
    monkeypatch.setattr(CheckProtocol, "standard", classmethod(lambda cls: SMALL))


@pytest.mark.usefixtures("quick")
def test_main_writes_checks_json_and_shows_the_bars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(PROJECT)  # where the lesson runs it
    folder = _package(
        tmp_path / "pkg",
        "import numpy as np\nfrom benchtop_lab_test_helpers import exact_fk as fk\n",
        "from benchtop_lab_test_helpers import reference_ik as ik\n",
    )
    helpers = tmp_path / "pkg" / "benchtop_lab_test_helpers.py"
    helpers.write_text(
        "import numpy as np\n"
        "from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget\n"
        "from benchtop_sim.kinematics import so101_chain\n"
        "CHAIN = so101_chain()\n"
        "def exact_fk(q):\n    return CHAIN.fk(np.radians(q)).position\n"
        "def reference_ik(t, s):\n"
        "    return np.degrees(DampedLeastSquaresIK(CHAIN).solve(IKTarget(t), np.radians(s)).q)\n",
        encoding="utf-8",
    )
    out = tmp_path / "checks.json"
    console, buffer = _console()
    code = main(PROJECT, ["--package-dir", str(folder), "--out", str(out)], console=console)
    text = buffer.getvalue()
    assert code == 0, text
    assert set(json.loads(out.read_text(encoding="utf-8"))) == {
        "fk_max_error_mm",
        "ik_median_error_mm",
        "ik_within_1cm",
    }
    assert "Pass bars for your kinematics" in text
    assert "Measured from your code" in text
    assert text.count("✓ met") == 3
    assert "\x1b[" not in text
    grade = "uv run benchtop grade rubric.yaml -p p1.expert:PickLiftFSM --out outputs/grade"
    assert f"PYTHONPATH={folder} {grade}" in text
    assert f"--submission {tmp_path}" in text  # checks.json is not in the project folder


@pytest.mark.usefixtures("quick")
def test_main_on_the_unfinished_starter_writes_no_values_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(PROJECT)
    out = tmp_path / "checks.json"
    out.write_text('{"fk_max_error_mm": 0.5}', encoding="utf-8")  # a stale value must not survive
    console, buffer = _console()
    code = main(PROJECT, ["--package-dir", str(PROJECT / "starter"), "--out", str(out)], console=console)
    text = buffer.getvalue()
    assert code == 1
    assert json.loads(out.read_text(encoding="utf-8")) == {}
    assert "TODO 1: complete fk()" in text
    assert "TODO 3: complete ik()" in text
    assert "fix what the table says" in text
    starter = os.path.relpath(PROJECT / "starter")  # shown as typed from the working directory
    assert f"uv run python tools/check_kinematics.py --package-dir {starter} --out {out}" in text


@pytest.mark.parametrize("broken", ["missing", "syntax"])
def test_main_on_a_package_that_does_not_load_empties_checks_json(tmp_path: Path, broken: str) -> None:
    folder = tmp_path / "pkg"
    if broken == "syntax":
        _package(folder, "def fk(q)\n    return q\n")
    out = tmp_path / "c.json"
    out.write_text('{"fk_max_error_mm": 0.5}', encoding="utf-8")  # a stale value must not survive
    console, buffer = _console()
    code = main(PROJECT, ["--package-dir", str(folder), "--out", str(out)], console=console)
    text = buffer.getvalue()
    assert code == 1
    assert json.loads(out.read_text(encoding="utf-8")) == {}
    assert ("There is no package 'p1'" if broken == "missing" else "SyntaxError") in text
    assert "Next step:" in text
    if broken == "syntax":  # the rerun command keeps the learner's options
        assert f"--package-dir {folder} --out {out}" in " ".join(text.split())


@pytest.mark.usefixtures("quick")
def test_main_prints_commands_that_work_from_another_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # neither the project nor its parent
    console, buffer = _console()
    out = tmp_path / "checks.json"
    assert main(PROJECT, ["--out", str(out)], console=console) == 1  # the unfinished starter
    text = " ".join(buffer.getvalue().split())
    assert f"uv run python {PROJECT / 'tools' / 'check_kinematics.py'} --out checks.json" in text


@pytest.mark.usefixtures("quick")
def test_main_prints_a_grade_command_that_works_from_the_repository_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(PROJECT.parent.parent)
    monkeypatch.setattr(p1_cli, "measure", lambda learner: _all_met())
    console, buffer = _console()
    assert main(PROJECT, ["--out", str(tmp_path / "checks.json")], console=console) == 0
    text = " ".join(buffer.getvalue().split())
    project = os.path.relpath(PROJECT)
    assert f"PYTHONPATH={project}/starter uv run benchtop grade {project}/rubric.yaml" in text
    assert f"--out {project}/outputs/grade --submission {tmp_path}" in text


@pytest.mark.usefixtures("quick")
def test_an_interrupted_measurement_leaves_no_old_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(learner: Learner) -> Measurement:
        raise KeyboardInterrupt

    monkeypatch.setattr(p1_cli, "measure", interrupted)
    out = tmp_path / "checks.json"
    out.write_text('{"fk_max_error_mm": 0.5}', encoding="utf-8")
    console, _ = _console()
    with pytest.raises(KeyboardInterrupt):
        main(PROJECT, ["--package-dir", str(PROJECT / "starter"), "--out", str(out)], console=console)
    assert json.loads(out.read_text(encoding="utf-8")) == {}


def _all_met() -> Measurement:
    return Measurement(
        (
            Measured("fk_max_error_mm", 1e-10, "exact"),
            Measured("ik_median_error_mm", 0.05, "exact"),
            Measured("ik_within_1cm", 1.0, "all"),
        )
    )


def test_fk_with_overflowing_coordinates_has_no_value() -> None:
    result = measure_fk(lambda q: np.full(3, 1e308), SMALL)
    assert result.value is None
    assert "too far away to be a position in metres" in result.detail


def test_measurement_values_hold_only_measured_checks() -> None:
    measurement = measure(Learner(fk=todo, ik=reference_ik, origin="x"), SMALL)
    assert isinstance(measurement, Measurement)
    assert set(measurement.values) == {"ik_median_error_mm", "ik_within_1cm"}
    assert math.isfinite(measurement.values["ik_median_error_mm"])
