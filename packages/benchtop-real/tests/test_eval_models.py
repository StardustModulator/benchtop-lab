# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`RealEvalLog`: the summary follows from the trials, and an edited log does not load."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from real_eval_examples import START, example_log

from benchtop_core.errors import BenchtopError
from benchtop_core.stats import wilson_interval
from benchtop_real.evaluation import (
    RealEvalLog,
    RobotRecord,
    Trial,
    load_log,
    new_log,
    save_log,
    summarise,
)


def _dict() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(example_log().model_dump_json())
    return data


def test_the_summary_counts_the_trials_with_a_wilson_interval() -> None:
    log = example_log()
    summary = log.summary
    interval = wilson_interval(15, 20)
    assert (summary.n, summary.successes, summary.rate) == (20, 15, 0.75)
    assert summary.lb95 == pytest.approx(interval.low)
    assert summary.ub95 == pytest.approx(interval.high)
    assert list(summary.zone_map) == ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]
    assert sum(cell.trials for cell in summary.zone_map.values()) == 20
    assert summary.zone_map["C3"].successes == 0
    assert summary.zone_map["C3"].rate == 0.0
    assert list(summary.failure_categories) == [
        "missed_grasp",
        "dropped_in_transport",
        "collision",
        "unstable_grasp",
    ]
    assert log.complete
    assert log.next_zone is None


def test_an_empty_log_has_no_rate_and_no_interval() -> None:
    summary = summarise([])
    assert (summary.n, summary.rate, summary.lb95, summary.ub95) == (0, None, None, None)
    assert all(cell.trials == 0 and cell.rate is None for cell in summary.zone_map.values())


def test_a_log_round_trips_through_json(tmp_path: Path) -> None:
    log = example_log()
    path = tmp_path / "real-eval.json"
    save_log(log, path)
    assert load_log(path) == log
    assert path.read_text(encoding="utf-8").endswith("}\n")
    assert not list(tmp_path.glob(".*.tmp")), "the atomic save leaves no temporary file"


def _set(path: str, value: object) -> Any:
    def edit(data: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        target: Any = data
        for part in parents:
            target = target[int(part)] if part.isdigit() else target[part]
        target[int(last) if last.isdigit() else last] = value

    return edit


def _unbalance_schedule(data: dict[str, Any]) -> None:
    """Move one trial to another zone, keeping trials and summary consistent: only the balance is wrong."""
    log = RealEvalLog.model_validate(data)
    counts = log.summary.zone_map
    source = next(zone for zone, cell in counts.items() if cell.trials == 3)
    target = next(zone for zone, cell in counts.items() if cell.trials == 3 and zone != source)
    index = log.protocol.schedule.index(source)
    schedule = list(log.protocol.schedule)
    schedule[index] = target
    trials = [trial.model_dump() for trial in log.trials]
    trials[index]["zone"] = target
    data["protocol"]["schedule"] = schedule
    data["trials"] = trials
    data["summary"] = json.loads(summarise([Trial.model_validate(t) for t in trials]).model_dump_json())


def _flip_first_success(data: dict[str, Any]) -> None:
    trial = next(item for item in data["trials"] if item["outcome"] == "success")
    trial.update(outcome="failure", failure_category="jitter")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set("summary.successes", 18), "summary.successes"),
        (_set("summary.lb95", 0.6), "summary.lb95"),
        (_set("summary.rate", 0.9), "summary.rate"),
        (_set("summary.zone_map.C3.successes", 2), "summary.zone_map"),
        (_set("summary.failure_categories", {}), "summary.failure_categories"),
        (_set("trials.0.zone", "A1"), "plan put it in"),
        (_set("trials.1.index", 7), "numbered"),
        (_flip_first_success, "summary.successes"),
        (_unbalance_schedule, "not a balanced plan"),
        (_set("trials.3.recorded", "2000-01-01T00:00:00+00:00"), "run backwards"),
        (_set("updated", "2030-01-01T00:00:00+00:00"), "time of the last trial"),
        (_set("protocol.schedule.0", "D4"), "zones the mat does not have"),
        (_set("protocol.trials", 21), "schedule lists"),
        (_set("protocol.zones", ["A1"]), "zones must be"),
        (_set("protocol.mat", "another-mat"), "mat"),
        (_set("robot.calibration_sha256", "xyz"), "calibration_sha256"),
        (_set("schema_version", 2), "schema_version|newer"),
        (_set("kind", "benchtop-calib-check"), "kind"),
        (_set("updated", "2026-12-04T09:00:00+00:00"), "updated is earlier"),
        (_set("extra", 1), "extra"),
    ],
)
def test_edited_logs_do_not_load(edit: Any, message: str) -> None:
    data = _dict()
    edit(data)
    with pytest.raises(ValidationError, match=message):
        RealEvalLog.model_validate(data)


def test_a_reordered_failure_count_does_not_load() -> None:
    data = _dict()
    counts = data["summary"]["failure_categories"]
    data["summary"]["failure_categories"] = dict(reversed(list(counts.items())))
    with pytest.raises(ValidationError, match="category order"):
        RealEvalLog.model_validate(data)


def test_more_trials_than_planned_do_not_load() -> None:
    log = example_log()
    extra = log.trials[-1].model_copy(update={"index": 21})
    data = json.loads(log.model_dump_json())
    data["trials"].append(json.loads(extra.model_dump_json()))
    with pytest.raises(ValidationError, match="only 20 planned"):
        RealEvalLog.model_validate(data)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"outcome": "failure"}, "needs a failure_category"),
        ({"outcome": "success", "failure_category": "collision"}, "has no failure_category"),
        ({"outcome": "failure", "failure_category": "other", "note": "  "}, "needs a note"),
        ({"outcome": "failure", "failure_category": "bumped"}, "failure_category"),
        ({"outcome": "maybe"}, "outcome"),
        ({"outcome": "success", "note": "x" * 501}, "note"),
        ({"outcome": "success", "video": ""}, "video"),
    ],
)
def test_trials_need_a_consistent_outcome_and_category(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Trial(index=1, zone="A1", recorded=START, **fields)


def test_with_trial_checks_the_plan() -> None:
    log = new_log(robot=RobotRecord(id="f"), task="t", policy="p", created=START)
    wrong_zone = next(zone for zone in ("A1", "A2") if zone != log.next_zone)
    with pytest.raises(ValidationError, match="plan put it in"):
        log.with_trial(Trial(index=1, zone=wrong_zone, outcome="success", recorded=START))
    added = log.with_trial(
        Trial(
            index=1, zone=log.protocol.schedule[0], outcome="success", recorded=START + timedelta(minutes=1)
        )
    )
    assert added.updated == START + timedelta(minutes=1)
    assert added.summary.successes == 1
    assert log.trials == [], "with_trial returns a new log"


def test_robot_record_defaults_and_bounds() -> None:
    robot = RobotRecord(id="f")
    assert (robot.type, robot.calibration_sha256, robot.calib_check) == ("so_follower", None, None)
    with pytest.raises(ValidationError):
        RobotRecord(id="")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "not a valid real evaluation log"),
        ('{"kind": "benchtop-real-eval"}', "not a valid real evaluation log"),
        (b"\xff\xfe", "Cannot read"),
    ],
)
def test_load_log_explains_what_is_wrong(tmp_path: Path, content: str | bytes, message: str) -> None:
    path = tmp_path / "real-eval.json"
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(BenchtopError, match=message) as error:
        load_log(path)
    assert error.value.fix


def test_load_log_of_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="Cannot read"):
        load_log(tmp_path / "absent.json")


def test_a_failed_save_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "real-eval.json"
    log = example_log()
    save_log(log, path)
    before = path.read_text(encoding="utf-8")

    def broken(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        save_log(log, path)
    assert path.read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_published_schema_is_current_and_validates_a_log(tmp_path: Path) -> None:
    from jsonschema import Draft202012Validator

    from benchtop_real.evaluation.schema import json_schema, main, render_schema

    published = Path(__file__).resolve().parents[3] / "docs" / "reference" / "schemas"
    stale = "run: uv run python -m benchtop_real.evaluation.schema"
    assert main(["--check", "--out", str(published)]) == 0, stale
    assert main(["--check", "--out", str(tmp_path)]) == 1
    assert main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / "real-eval.schema.json").read_text(encoding="utf-8") == render_schema()
    schema = json_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_dict())
    assert schema["$id"].endswith("/real-eval.schema.json")
    assert "description" in schema["properties"]["trials"]
