# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`DoctorReport` round trips, and refuses a status, penalty or score that its findings do not support."""

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import parse_document
from benchtop_data import DoctorDataset, DoctorReport, run_checks
from benchtop_data.models import DatasetSummary, Finding
from benchtop_data.scoring import Severity
from benchtop_data.synthetic import replace_episode, synthetic_dataset


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


@pytest.fixture(scope="module")
def broken_report(clean: DoctorDataset) -> DoctorReport:
    """A report with an error (D1), a warning (D4) and passed checks."""
    state = clean.episodes[3].values["observation.state"].copy()
    state[5, 0] = np.nan
    dataset = replace_episode(clean, 3, **{"observation.state": state})
    episode = clean.episodes[4]
    action, measured = episode.values["action"], episode.values["observation.state"]
    frames = len(action) + 60
    dataset = replace_episode(
        dataset,
        4,
        action=np.concatenate([action[:1].repeat(60, axis=0), action]),
        timestamp=np.arange(frames) / clean.fps,
        frame_index=np.arange(frames),
        **{"observation.state": np.concatenate([measured[:1].repeat(60, axis=0), measured])},
    )
    return run_checks(replace(dataset, declared_frames=dataset.n_frames), only=["D1", "D3", "D4", "D5"])


def _doc(report: DoctorReport) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(report.model_dump_json())
    return doc


def _parse(doc: object) -> DoctorReport:
    return parse_document(DoctorReport, doc, source="doctor-report.json", fix="run the doctor again")


def test_round_trip_through_json(clean: DoctorDataset) -> None:
    report = run_checks(clean)
    assert report.score == 100
    assert [c.check_id for c in report.checks] == [
        "D1",
        "D2",
        "D3",
        "D4",
        "D5",
        "D6",
        "D7",
        "D8",
        "D9",
        "D10",
        "D11",
        "D12",
        "D13",
        "D14",
        "D15",
        "D16",
        "D17",
    ]
    again = _parse(_doc(report))
    assert again == report
    assert again.generator.startswith("benchtop-data ")
    assert again.dataset.path == clean.path
    assert again.counts() == {Severity.ERROR: 0, Severity.WARNING: 0, Severity.INFO: 0}


def test_report_with_findings_round_trips(broken_report: DoctorReport) -> None:
    assert broken_report.has_errors
    assert broken_report.score is not None
    assert broken_report.score <= 50
    assert _parse(_doc(broken_report)) == broken_report
    assert broken_report.findings_for("D1")


def test_edited_score_is_refused(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["score"] = 97
    with pytest.raises(BenchtopError, match=r"score: is 97, but the checks give 50"):
        _parse(doc)


def test_dropping_a_finding_is_refused(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["findings"] = [f for f in doc["findings"] if f["check_id"] != "D1"]
    with pytest.raises(
        BenchtopError, match=r"checks\[0\]\.status: is failed, but its findings make it passed"
    ):
        _parse(doc)


def test_edited_penalty_is_refused(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["checks"][0]["penalty"] = 0.5
    with pytest.raises(BenchtopError, match=r"checks\[0\]\.penalty: is 0\.5, but its findings give 1"):
        _parse(doc)


def test_an_edited_warning_is_refused(broken_report: DoctorReport) -> None:
    """Review S31: making a warning name fewer episodes must not quietly raise the score."""
    doc = _doc(broken_report)
    position = next(i for i, f in enumerate(doc["findings"]) if f["severity"] == "warning")
    check = next(
        i for i, c in enumerate(doc["checks"]) if c["check_id"] == doc["findings"][position]["check_id"]
    )
    doc["findings"][position]["episodes"] = []
    with pytest.raises(
        BenchtopError, match=rf"checks\[{check}\]\.penalty: is 0\.24, but its findings give 0\.2"
    ):
        _parse(doc)


def test_findings_of_unknown_or_skipped_checks_are_refused(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["findings"][0]["check_id"] = "D9"
    with pytest.raises(BenchtopError, match=r"findings\[0\]\.check_id: D9 is not in checks"):
        _parse(doc)
    doc = _doc(broken_report)
    doc["checks"][1] = {**doc["checks"][1], "status": "skipped", "penalty": 0.0, "skipped_reason": "x"}
    doc["findings"].append({**doc["findings"][-1], "check_id": doc["checks"][1]["check_id"]})
    with pytest.raises(BenchtopError, match="was skipped, so it has no findings"):
        _parse(doc)


def test_order_and_duplicates_are_refused(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["checks"] = list(reversed(doc["checks"]))
    with pytest.raises(BenchtopError, match="checks must be in check order"):
        _parse(doc)
    doc = _doc(broken_report)
    doc["checks"].append(doc["checks"][-1])
    with pytest.raises(BenchtopError, match="each check may appear once"):
        _parse(doc)
    doc = _doc(broken_report)
    doc["findings"] = list(reversed(doc["findings"]))
    with pytest.raises(BenchtopError, match="findings must be ordered by check"):
        _parse(doc)


def test_plots_must_belong_to_a_check(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["plots"] = [{"check_id": "D1", "title": "t", "path": "d1.svg", "alt": "a"}]
    assert _parse(doc).plots[0].path == "d1.svg"
    doc["plots"][0]["check_id"] = "D7"
    with pytest.raises(BenchtopError, match="every plot must illustrate a check"):
        _parse(doc)


def _finding(**changes: Any) -> dict[str, Any]:
    base = {
        "check_id": "D1",
        "severity": "warning",
        "title": "t",
        "detail": "d",
        "fix": "f",
        "docs_url": "u",
        "episodes": [1, 4],
    }
    return base | changes


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"episodes": [4, 1]}, "increasing order"),
        ({"episodes": [1, 1]}, "increasing order"),
        ({"episodes": [-1]}, "increasing order"),
        ({"check_id": "D01"}, "String should match pattern"),
        ({"check_id": "X1"}, "String should match pattern"),
        ({"penalty": 0.2}, "Extra inputs are not permitted"),
        ({"detail": ""}, "at least 1 character"),
        ({"title": ""}, "at least 1 character"),
        ({"bogus": 1}, "Extra inputs are not permitted"),
    ],
)
def test_invalid_findings(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Finding.model_validate(_finding(**changes))


def test_dataset_summary_needs_exactly_one_source() -> None:
    base = {"codebase_version": "v3.0", "fps": 30, "robot_type": None, "n_episodes": 0, "n_frames": 0}
    assert DatasetSummary.model_validate(base | {"repo_id": "a/b", "features": []}).repo_id == "a/b"
    for sources in ({}, {"repo_id": "a/b", "path": "/x"}):
        with pytest.raises(ValueError, match="exactly one of repo_id"):
            DatasetSummary.model_validate(base | sources | {"features": []})


def test_skipped_check_needs_a_reason_and_no_penalty(broken_report: DoctorReport) -> None:
    doc = _doc(broken_report)
    doc["checks"][1]["status"] = "skipped"
    doc["findings"] = [f for f in doc["findings"] if f["check_id"] != doc["checks"][1]["check_id"]]
    with pytest.raises(BenchtopError, match="skipped_reason is required"):
        _parse(doc)
    doc["checks"][1] |= {"skipped_reason": "x", "penalty": 0.5}
    with pytest.raises(BenchtopError, match="a skipped check has no penalty"):
        _parse(doc)


def test_newer_schema_version_is_refused(clean: DoctorDataset) -> None:
    doc = _doc(run_checks(clean, only=["D1"]))
    doc["schema_version"] = 2
    with pytest.raises(BenchtopError, match="schema_version"):
        _parse(doc)


def test_an_edited_episode_count_is_refused(broken_report: DoctorReport) -> None:
    """Penalties depend on the episode count, so changing it must not load."""
    doc = _doc(broken_report)
    doc["dataset"]["n_episodes"] = 200
    with pytest.raises(BenchtopError, match=r"penalty: is 0\.24, but its findings give 0\.204"):
        _parse(doc)
