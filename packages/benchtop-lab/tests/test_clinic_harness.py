# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The clinic's deployment harness (ADR-068): records, PLAN's bar, and `fixes_restored` in the P7 checker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers.p7_debugging_clinic import CASES, CLEAN, FIXES, SHEET, measure, measure_restored
from benchtop_lab.clinic import CASE_FILE, CaseFile, Deployment, assign
from benchtop_lab.clinic.diagnosis import EVIDENCE_WORDS, FIX_WORDS, load_sheet
from benchtop_lab.clinic.harness import (
    EVALUATION_EPISODES,
    MAX_EPISODES,
    RESTORE_WITHIN,
    compare,
    evaluation_seeds,
    read_case,
)
from benchtop_lab.clinic.models import DEPLOYMENT_FILE, DeployedPolicy, DeploymentRecord

SEED = 7
ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "projects" / "p7_debugging_clinic"
DEPLOYMENT = Deployment(task="pick_place", environment_state=("cube.x", "tracker.x"))


def _record(
    wins: int,
    *,
    label: str = "case-1",
    variant: str = "case",
    episodes: int = EVALUATION_EPISODES,
    sha: str = "a",
    kind: str = "checkpoint",
    seed: int = SEED,
    deployment: Deployment = DEPLOYMENT,
) -> DeploymentRecord:
    return DeploymentRecord(
        label=label,
        seed=seed,
        variant=variant,  # type: ignore[arg-type]
        deployment=deployment,
        policy=DeployedPolicy(kind=kind, ref="policy", sha256=sha * 64),  # type: ignore[arg-type]
        seeds=tuple(range(1_000_000_000, 1_000_000_000 + episodes)),
        successes=tuple(index < wins for index in range(episodes)),
        generator="benchtop-lab test",
    )


def _clean(wins: int, **options: object) -> DeploymentRecord:
    return _record(wins, variant="clean", sha="b", **options)  # type: ignore[arg-type]


# --- evaluation seeds and records ----------------------------------------------------------------------


def test_evaluation_seeds_are_the_val_splits_first_and_the_same_for_every_case() -> None:
    seeds = evaluation_seeds()
    assert len(seeds) == EVALUATION_EPISODES == 50
    assert seeds[0] == 1_000_000_000
    assert seeds == tuple(range(1_000_000_000, 1_000_000_050))
    assert evaluation_seeds(5) == seeds[:5]


@pytest.mark.parametrize("episodes", [0, -1, MAX_EPISODES + 1])
def test_evaluation_seeds_refuse_a_size_out_of_range(episodes: int) -> None:
    with pytest.raises(ValueError, match="1 to 1000 episodes"):
        evaluation_seeds(episodes)


def test_a_record_needs_one_outcome_per_distinct_seed() -> None:
    good = _record(3)
    assert good.success_rate == pytest.approx(3 / EVALUATION_EPISODES)
    with pytest.raises(ValidationError, match="one per seed"):
        DeploymentRecord.model_validate(good.model_dump() | {"successes": [True]})
    with pytest.raises(ValidationError, match="listed twice"):
        DeploymentRecord.model_validate(good.model_dump() | {"seeds": [1] * EVALUATION_EPISODES})


def test_a_record_never_names_the_fault_or_the_hidden_conditions() -> None:
    text = _record(3).model_dump_json()
    assert "perturbation" not in text
    assert "fault" not in text
    assert "appended" not in text


def test_read_case_says_what_to_deploy_when_the_folder_is_not_a_case(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match=r"has no case\.json") as missing:
        read_case(tmp_path)
    assert "benchtop clinic deploy" in (missing.value.fix or "")
    (tmp_path / CASE_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(BenchtopError, match="not a readable case file"):
        read_case(tmp_path)


# --- PLAN's bar -----------------------------------------------------------------------------------------


def test_the_bar_matches_the_provisional_threshold() -> None:
    thresholds = json.loads((ROOT / "baselines" / "calibration" / "thresholds.json").read_text("utf-8"))
    text = json.dumps(thresholds)
    assert '"fix_restores_within"' in text
    found = [
        item
        for item in _walk(thresholds)
        if isinstance(item, dict) and item.get("id") == "fix_restores_within"
    ]
    assert len(found) == 1
    assert found[0]["value"] == RESTORE_WITHIN == 0.10


def _walk(node: object) -> list[object]:
    items = [node]
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
    for child in children:
        items.extend(_walk(child))
    return items


@pytest.mark.parametrize(
    ("mine", "clean", "restored"),
    [
        (30, 30, True),  # as good as the baseline
        (35, 30, True),  # better
        (25, 30, True),  # exactly 10 points below: within
        (24, 30, False),  # 12 points below
        (0, 30, False),  # the fault is still there
    ],
)
def test_a_fix_restores_a_case_within_ten_points_of_the_clean_baseline(
    mine: int, clean: int, restored: bool
) -> None:
    verdict = compare(_record(mine), _clean(clean))
    assert verdict.restored is restored
    assert f"{mine * 2} %" in verdict.why
    assert f"{clean * 2} %" in verdict.why


@pytest.mark.parametrize("clean", [0, 3, 5])
def test_a_baseline_that_rarely_succeeds_cannot_show_a_fix_restores_anything(clean: int) -> None:
    verdict = compare(_record(0), _clean(clean))
    assert verdict.restored is None
    assert "cannot show that a fix restores anything" in verdict.why


@pytest.mark.parametrize(
    ("fixed", "baseline", "reason"),
    [
        (_record(30, variant="clean", sha="c"), _clean(30), "not of the assigned case"),
        (_record(30), _record(30, sha="b"), "not of a clean variant"),
        (_record(30, label="case-2"), _clean(30), "different cases"),
        (_record(30, seed=8), _clean(30), "different cases"),
        (_record(30, deployment=Deployment(task="pick_place", environment_state=())), _clean(30), "deployed"),
        (_record(9, episodes=10), _clean(9, episodes=10), "fewer than 50 episodes"),
        (_record(30, episodes=60), _clean(30), "different evaluation seeds"),
        (_record(30, kind="expert"), _clean(30), "scripted expert"),
        (_record(30), _clean(30, kind="expert"), "scripted expert"),
        (_record(30, sha="b"), _clean(30), "the baseline's own checkpoint"),
    ],
)
def test_records_that_cannot_be_compared_are_refused_with_the_reason(
    fixed: DeploymentRecord, baseline: DeploymentRecord, reason: str
) -> None:
    verdict = compare(fixed, baseline)
    assert verdict.restored is None
    assert verdict.why.startswith("not compared: ")
    assert reason in verdict.why


# --- fixes_restored in the P7 checker -------------------------------------------------------------------


def _sheet(hand_in: Path) -> None:
    answers = {
        case.label: {
            "diagnosis": case.fault.number,
            "evidence": " ".join(["seen"] * EVIDENCE_WORDS),
            "fix": " ".join(["done"] * FIX_WORDS),
        }
        for case in assign(SEED)
    }
    path = hand_in / SHEET
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema_version": 1, "seed": SEED, "vision": False, "cases": answers}
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _put(path: Path, record: DeploymentRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(), encoding="utf-8")


def _deployed(hand_in: Path, label: str, mine: int, clean: int) -> None:
    _put(hand_in / FIXES / label / DEPLOYMENT_FILE, _record(mine, label=label))
    _put(hand_in / CLEAN / f"{label}-clean" / DEPLOYMENT_FILE, _clean(clean, label=label))


def test_without_deployments_fixes_restored_has_no_value_and_says_how_to_deploy(tmp_path: Path) -> None:
    _sheet(tmp_path)
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values["diagnoses_correct"] == 6
    assert "fixes_restored" not in measurement.values
    note = measurement.notes["fixes_restored"]
    assert "benchtop clinic deploy outputs/fixes/case-N" in note
    assert "outputs/clean/" in note


def test_fixes_restored_counts_the_cases_within_the_bar(tmp_path: Path) -> None:
    _sheet(tmp_path)
    for label, mine in (("case-1", 30), ("case-2", 28), ("case-3", 25), ("case-4", 31), ("case-5", 10)):
        _deployed(tmp_path, label, mine, 30)
    measurement = measure(PROJECT, tmp_path)
    assert measurement.values["fixes_restored"] == 4
    note = measurement.notes["fixes_restored"]
    assert "4 of 6 fixed policies" in note
    assert "case-1: restored, 60 % vs clean 60 % (50 episodes)" in note
    assert "case-5: not restored, 20 %" in note
    assert "1 not deployed" in note
    for case in assign(SEED):
        assert case.fault.id not in note


def test_a_fix_without_a_clean_baseline_is_not_compared(tmp_path: Path) -> None:
    _sheet(tmp_path)
    _put(tmp_path / FIXES / "case-2" / DEPLOYMENT_FILE, _record(30, label="case-2"))
    measured = measure_restored(load_sheet(tmp_path / SHEET), tmp_path)
    assert measured.value == 0
    assert "no clean baseline in outputs/clean/case-2-clean/deployment.json" in measured.detail


def test_unreadable_and_mismatched_records_are_refused(tmp_path: Path) -> None:
    _sheet(tmp_path)
    (tmp_path / FIXES / "case-1").mkdir(parents=True)
    (tmp_path / FIXES / "case-1" / DEPLOYMENT_FILE).write_text("{}", encoding="utf-8")
    _put(tmp_path / FIXES / "case-2" / DEPLOYMENT_FILE, _record(30, label="case-2", seed=8))
    _put(tmp_path / CLEAN / "case-2-clean" / DEPLOYMENT_FILE, _clean(30, label="case-2", seed=8))
    _put(tmp_path / FIXES / "case-3" / DEPLOYMENT_FILE, _record(30, label="case-3"))
    (tmp_path / CLEAN / "case-3-clean").mkdir(parents=True)
    (tmp_path / CLEAN / "case-3-clean" / DEPLOYMENT_FILE).write_text("[", encoding="utf-8")
    measured = measure_restored(load_sheet(tmp_path / SHEET), tmp_path)
    assert measured.value == 0
    assert "case-1: not compared: deployment.json is not a readable deployment record" in measured.detail
    assert "case-2: not compared: the fixed policy was deployed in another seed's case" in measured.detail
    assert "case-3: not compared: deployment.json is not a readable deployment record" in measured.detail


def test_a_record_deployed_unlike_the_generated_case_is_refused(tmp_path: Path) -> None:
    _sheet(tmp_path)
    folder = tmp_path / CASES / "case-1"
    folder.mkdir(parents=True)
    case = CaseFile(
        label="case-1",
        seed=SEED,
        instruction="Move the red cube into the box.",
        episodes=10,
        digest="0" * 64,
        deployment=Deployment(task="pick_place", environment_state=("cube.x",)),
        generator="test",
    )
    (folder / CASE_FILE).write_text(case.model_dump_json(), encoding="utf-8")
    _deployed(tmp_path, "case-1", 30, 30)
    measured = measure_restored(load_sheet(tmp_path / SHEET), tmp_path)
    assert measured.value == 0
    assert "the deployment differs from the generated case's" in measured.detail


def test_records_copied_into_another_cases_folder_are_not_counted_twice(tmp_path: Path) -> None:
    _sheet(tmp_path)
    _deployed(tmp_path, "case-1", 30, 30)
    _put(tmp_path / FIXES / "case-3" / DEPLOYMENT_FILE, _record(30, label="case-1"))
    _put(tmp_path / CLEAN / "case-3-clean" / DEPLOYMENT_FILE, _clean(30, label="case-1"))
    measured = measure_restored(load_sheet(tmp_path / SHEET), tmp_path)
    assert measured.value == 1
    assert "case-3: not compared: a record in case-3's folder is of another case" in measured.detail
