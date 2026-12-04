# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What the dataset doctor sees in each clinic case: its own check, or nothing (`Fault.doctor_check`).

Some faults are the doctor's to find (a recalibrated joint, stale statistics, a lag, idle starts, a flipped
gripper); the others leave the data looking healthy, which is why the clinic exists. The clean variants must
pass without a warning, so a learner who trusts a clean report is not misled.
"""

from functools import cache
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchtop_data import diagnose
from benchtop_data.scoring import Severity
from benchtop_lab.cli import app
from benchtop_lab.clinic import FAULTS, AssignedCase
from benchtop_lab.clinic.build import BuiltCase, build_case
from benchtop_lab.clinic.write import DATASET_DIR, write_case

pytestmark = pytest.mark.slow

EPISODES = 20
SEEDS = (11, 12)
STATE_FAULTS = tuple(fault for fault in FAULTS if not FAULTS[fault].vision)


@cache
def _built(fault: str, seed: int, *, clean: bool = False) -> BuiltCase:
    case = AssignedCase("case-1", 1, FAULTS[fault], seed, False, 1_000 * seed)
    return build_case(case, EPISODES, clean=clean)


def _found(built: BuiltCase) -> set[str]:
    assert built.dataset is not None
    report = diagnose(built.dataset)
    return {finding.check_id for finding in report.findings if finding.severity is not Severity.INFO}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fault", STATE_FAULTS)
def test_the_doctor_reports_exactly_the_faults_it_can_see(fault: str, seed: int) -> None:
    found = _found(_built(fault, seed))
    check = FAULTS[fault].doctor_check
    if check is None:
        assert found == set(), found  # invisible to the doctor: the learner must look elsewhere
    elif fault == "calibration-offset":
        # a joint read 15° off may also leave the arm's range (D5), which points the same way
        assert check in found
        assert found <= {check, "D5"}
    else:
        assert found == {check}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fault", ["calibration-offset", "leader-in-view", "mixed-strategies"])
def test_clean_variants_pass_without_a_warning(fault: str, seed: int) -> None:
    assert _found(_built(fault, seed, clean=True)) == set()


def test_benchtop_data_check_finds_the_recalibrated_joint_on_disk(tmp_path: Path) -> None:
    built = _built("calibration-offset", SEEDS[0])
    case = write_case(built, tmp_path, episodes=EPISODES)
    data = case.folder / DATASET_DIR
    reference = data / "meta" / "benchtop" / "calibration-reference.json"
    result = CliRunner().invoke(
        app, ["data", "check", str(data), "--calibration-reference", str(reference), "--only", "D17"]
    )
    assert result.exit_code == 0, result.stderr  # a warning does not fail the default gate
    assert "D17" in result.stdout
    assert "differs from the reference" in result.stdout
