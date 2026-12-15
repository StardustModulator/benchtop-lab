# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop clinic deploy` on real cases: the expert, a real checkpoint through the tracker, the CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from benchtop_core.errors import BenchtopError
from benchtop_lab.cli import app
from benchtop_lab.clinic import assign
from benchtop_lab.clinic.harness import deploy, evaluation_seeds
from benchtop_lab.clinic.models import DEPLOYMENT_FILE, DeploymentRecord

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.slow

SEED = 0


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seed 0's case-1 and its clean variant, two episodes each (a state case: 17 environment numbers)."""
    from benchtop_lab.clinic.build import build_case
    from benchtop_lab.clinic.write import write_case

    out = tmp_path_factory.mktemp("clinic")
    case = assign(SEED)[0]
    assert not case.fault.vision
    for clean in (False, True):
        write_case(build_case(case, 2, clean=clean), out, episodes=2)
    return out


def test_the_expert_solves_the_case_and_its_record_is_complete(cases: Path) -> None:
    seen: list[tuple[int, bool]] = []
    record = deploy(cases / "case-1", "expert", episodes=3, on_episode=lambda n, s: seen.append((n, s)))
    assert record.policy.kind == "expert"
    assert record.variant == "case"
    assert (record.label, record.seed, record.vision) == ("case-1", SEED, False)
    assert record.seeds == evaluation_seeds(3)
    assert record.successes == (True, True, True)
    assert seen == [(1, True), (2, True), (3, True)]
    clean = deploy(cases / "case-1-clean", "expert", episodes=1)
    assert clean.variant == "clean"
    assert clean.deployment == record.deployment


def test_a_checkpoint_reads_the_seventeen_numbers_the_case_gives(cases: Path, tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_mlp

    checkpoint = save_tiny_mlp(tmp_path / "policy", environment_state=17)
    record = deploy(cases / "case-1", str(checkpoint), episodes=2, base=tmp_path)
    assert record.policy.kind == "checkpoint"
    assert record.policy.ref == "policy"
    assert len(record.policy.sha256) == 64
    assert len(record.successes) == 2
    again = deploy(cases / "case-1-clean", str(checkpoint), episodes=1, base=tmp_path)
    assert again.policy.sha256 == record.policy.sha256


def test_a_checkpoint_trained_without_the_tracker_cannot_be_deployed(cases: Path, tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_mlp

    checkpoint = save_tiny_mlp(tmp_path / "policy", environment_state=14)
    with pytest.raises(BenchtopError, match="17 values; the checkpoint reads 14") as refused:
        deploy(cases / "case-1", str(checkpoint), episodes=1)
    assert "cannot be deployed in case-1" in refused.value.what
    assert "the tracker included" in (refused.value.cause or "")
    assert "fix_case.py --fix leader-in-view" in (refused.value.fix or "")


def test_a_checkpoint_with_a_pickle_is_refused(cases: Path, tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_mlp

    checkpoint = save_tiny_mlp(tmp_path / "policy", environment_state=17)
    (checkpoint / "extra.pkl").write_bytes(b"\x80\x04N.")
    with pytest.raises(BenchtopError, match="can run code when loaded"):
        deploy(cases / "case-1", str(checkpoint), episodes=1)


def test_the_cli_writes_the_record_into_the_case_folder(cases: Path, tmp_path: Path) -> None:
    import shutil

    folder = tmp_path / "case-1"
    shutil.copytree(cases / "case-1", folder)
    result = CliRunner().invoke(
        app, ["clinic", "deploy", str(folder), "--policy", "expert", "--episodes", "2"]
    )
    assert result.exit_code == 0, result.output
    assert "2 of 2 episodes succeeded (100 %)" in result.output
    assert "never counts it" in result.output
    assert "\x1b[" not in result.output  # not a terminal: plain text, no colour codes or spinner
    record = DeploymentRecord.model_validate_json((folder / DEPLOYMENT_FILE).read_bytes())
    assert record.successes == (True, True)


def test_the_cli_says_what_to_pass_when_the_policy_is_not_a_checkpoint(cases: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["clinic", "deploy", str(cases / "case-1"), "--policy", str(tmp_path)])
    assert result.exit_code == 2
    assert "is not a LeRobot checkpoint" in result.output
    assert "pretrained_model" in result.output
    result = CliRunner().invoke(app, ["clinic", "deploy", str(tmp_path), "--policy", "expert"])
    assert result.exit_code == 2
    assert "has no case.json" in result.output
