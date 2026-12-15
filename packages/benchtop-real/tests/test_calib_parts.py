# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference poses, the pure analysis, the report model and its schema, and the Markdown report."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from benchtop_real.calib import (
    REFERENCE_POSES,
    ArmRecord,
    CalibCheckReport,
    PoseCapture,
    Thresholds,
    analysis,
    ramp,
    render_markdown,
)
from benchtop_real.calib.report import magnitude, signed, summary_line, target_text, threshold_text
from benchtop_sim.so101 import JOINTS

REST = (0.0, -95.0, 90.0, 60.0, 0.0, 0.0)
SHA = "ab" * 32


def _values(*numbers: float) -> dict[str, float]:
    return dict(zip(JOINTS, numbers, strict=True))


# --- poses -----------------------------------------------------------------------------------------------


def test_reference_poses_stay_well_inside_the_joint_limits() -> None:
    assert len({pose.name for pose in REFERENCE_POSES}) == len(REFERENCE_POSES) == 7
    assert REFERENCE_POSES[0].target[:5] == (0.0,) * 5, "the check starts at the calibration pose"
    for pose in REFERENCE_POSES:
        assert pose.instruction.endswith(".")
        for limits, value in zip(analysis.REAL_LIMITS, pose.target, strict=True):
            margin = 5.0 if limits.unit == "percent" else 15.0
            assert limits.low + margin <= value <= limits.high - margin, (pose.name, limits.joint, value)


def test_every_joint_is_exercised_by_the_poses() -> None:
    for index, joint in enumerate(JOINTS):
        values = [pose.target[index] for pose in REFERENCE_POSES]
        assert max(values) - min(values) >= 40.0, joint


def test_ramp_caps_every_step_and_ends_exactly_on_target() -> None:
    target = (45.0, -30.0, 30.0, 15.0, 0.0, 10.0)
    waypoints = ramp(REST, target, 1.0)
    assert waypoints[-1] == target
    previous: tuple[float, ...] = REST
    for waypoint in waypoints:
        assert max(abs(b - a) for a, b in zip(previous, waypoint, strict=True)) <= 1.0 + 1e-9
        previous = waypoint
    assert len(waypoints) == 65  # the shoulder lift moves furthest, 65°
    assert ramp(target, target, 1.0) == []
    assert ramp((0.0,), (0.5,), 1.0) == [(0.5,)]


@pytest.mark.parametrize(
    ("start", "target", "step", "message"),
    [
        ((0.0,), (1.0, 2.0), 1.0, "joints"),
        ((0.0,), (1.0,), 0.0, "positive"),
        ((0.0,), (1.0,), float("nan"), "positive"),
    ],
)
def test_ramp_rejects_bad_input(
    start: tuple[float, ...], target: tuple[float, ...], step: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ramp(start, target, step)


# --- analysis --------------------------------------------------------------------------------------------


def _capture(
    index: int,
    follower: dict[str, float],
    leader: dict[str, float],
    name: str = "p",
    target: dict[str, float] | None = None,
) -> PoseCapture:
    return analysis.capture(
        index=index,
        name=f"{name}{index}",
        target=leader if target is None else target,
        follower=[follower],
        leader=[leader],
        attempts=1,
    )


def test_capture_averages_and_measures_spread_and_tracking() -> None:
    item = analysis.capture(
        index=1,
        name="calibration",
        target=_values(0, 0, 0, 0, 0, 50),
        follower=[_values(1, 0, 0, 0, 0, 50), _values(3, 0, 0, 0, 0, 50)],
        leader=[_values(0, 0, 0, 0, 0, 49), _values(0, 0, 0, 0, 0, 51)],
        attempts=2,
        goal=_values(2.5, 0, 0, 0, 0, 50),
    )
    assert item.follower["shoulder_pan"] == 2.0
    assert item.offset["shoulder_pan"] == 2.0
    assert item.offset["gripper"] == 0.0
    assert item.spread == 2.0
    assert item.tracking_error is not None
    assert item.tracking_error["shoulder_pan"] == 0.5
    with pytest.raises(ValueError, match="same number"):
        analysis.capture(index=1, name="x", target={}, follower=[], leader=[], attempts=1)


def test_joint_results_flag_the_worst_pose_and_out_of_range_readings() -> None:
    zero = _values(0, 0, 0, 0, 0, 50)
    captures = [
        _capture(1, _values(1, 0, 0, 0, 170, 50), zero),  # a full-turn wrist roll is fine on a real arm
        _capture(2, _values(-2.5, 0, 0, 0, 0, 50), _values(0, 0, 0, 0, 0, 50)),
        _capture(
            3, _values(0, 0, 0, 0, 0, 50), _values(112.0, 0, 0, 0, 0, 50), target=zero
        ),  # past the pan's stop
    ]
    results = analysis.joint_results(captures, Thresholds())
    pan = results[0]
    assert pan.worst_pose == "p3"
    assert pan.max_abs_offset == 112.0
    assert pan.mean_offset == pytest.approx((1 - 2.5 - 112) / 3)
    assert pan.status == "fail"
    assert pan.outside_limits == ["p3"]
    assert results[4].outside_limits == []
    assert results[4].status == "fail"  # but the roll offset of 170° fails
    assert analysis.verdict(results) == "fail"
    notes = analysis.notes(captures, results)
    assert notes[0].startswith("shoulder_pan read outside the SO-101's limits in p3")
    assert any("Pose 3 (p3) was more than 20" in note for note in notes)
    with pytest.raises(ValueError, match="at least one"):
        analysis.joint_results([], Thresholds())


def test_limit_tolerance_absorbs_rounding() -> None:
    zero = _values(0, 0, 0, 0, 0, 50)
    just_past = _values(110.9, 0, 0, 0, 0, 100.5)
    results = analysis.joint_results(
        [_capture(1, just_past, just_past), _capture(2, zero, zero)], Thresholds()
    )
    assert results[0].outside_limits == []
    assert results[5].outside_limits == []


def test_real_limits_widen_only_the_wrist_roll() -> None:
    by_joint = {limits.joint: limits for limits in analysis.REAL_LIMITS}
    assert (by_joint["wrist_roll"].low, by_joint["wrist_roll"].high) == (-180.0, 180.0)
    assert (by_joint["gripper"].low, by_joint["gripper"].high, by_joint["gripper"].unit) == (
        0.0,
        100.0,
        "percent",
    )
    assert by_joint["shoulder_pan"].high == pytest.approx(110.0, abs=0.01)


# --- report model and schema -----------------------------------------------------------------------------


def _report_dict(offset: float = 1.0, lift: float = 0.0) -> dict[str, Any]:
    zero = _values(0, 0, 0, 0, 0, 50)
    captures = [
        _capture(1, _values(offset, lift, 0, 0, 0, 50), zero, name="calibration"),
        _capture(2, _values(offset / 2, 0, 0, 0, 0, 50), zero, name="calibration"),
    ]
    results = analysis.joint_results(captures, Thresholds())
    arm = {"port": "/dev/ttyACM0", "calibration_file": "/c/x.json", "calibration_sha256": SHA}
    report = CalibCheckReport(
        created=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        generator="0.1.0",
        mode="passive",
        follower=ArmRecord(role="follower", id="f", **arm),
        leader=ArmRecord(role="leader", id="l", **arm),
        thresholds=Thresholds(),
        samples_per_pose=15,
        poses=captures,
        joints=results,
        verdict=analysis.verdict(results),
        notes=analysis.notes(captures, results),
    )
    data: dict[str, Any] = json.loads(report.model_dump_json())
    return data


def test_report_round_trips_through_json() -> None:
    data = _report_dict()
    report = CalibCheckReport.model_validate(data)
    assert report.verdict == "pass"
    assert report.kind == "benchtop-calib-check"
    assert CalibCheckReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d["joints"][0].update(status="fail"), "does not follow from max_abs_offset"),
        (lambda d: d.update(verdict="fail"), "verdict 'fail' does not follow"),
        (lambda d: d["joints"][0].update(threshold=10.0, max_abs_offset=4.0), "is not the report's"),
        (lambda d: d["leader"].update(role="follower"), "roles"),
        (lambda d: d["follower"].update(calibration_sha256="xyz"), "pattern"),
        (lambda d: d.update(created="2026-12-04T10:00:00"), "timezone"),
        (lambda d: d.update(schema_version=2), "newer"),
        (
            lambda d: d["joints"][0].update(max_abs_offset=0.5, status="pass"),
            "does not follow from the poses",
        ),
        (lambda d: d["joints"][0].update(mean_offset=0.0), "mean_offset"),
        (lambda d: d["joints"][0].update(worst_pose="nowhere"), "worst_pose"),
        (lambda d: d["joints"][0].update(outside_limits=["nowhere"]), "unknown poses"),
        (lambda d: d["joints"][5].update(unit="deg"), "unit"),
        (lambda d: d.update(joints=[d["joints"][0]] * 6), "once each"),
        (lambda d: d["poses"][0]["offset"].pop("gripper"), "must list"),
        (lambda d: d["poses"][0]["follower"].update(shoulder_pan=9.0), "not follower minus leader"),
        (lambda d: d["poses"][1].update(index=5), "numbered"),
        (lambda d: d["poses"][1].update(name=d["poses"][0]["name"]), "unique"),
    ],
)
def test_edited_reports_do_not_load(edit: Any, message: str) -> None:
    data = _report_dict()
    edit(data)
    with pytest.raises(ValidationError, match=message):
        CalibCheckReport.model_validate(data)


def test_published_schema_is_current_and_validates_a_report(tmp_path: Path) -> None:
    from jsonschema import Draft202012Validator

    from benchtop_real.calib.schema import json_schema, main, render_schema

    published = Path(__file__).resolve().parents[3] / "docs" / "reference" / "schemas"
    assert main(["--check", "--out", str(published)]) == 0, "run: uv run python -m benchtop_real.calib.schema"
    assert main(["--check", "--out", str(tmp_path)]) == 1
    assert main(["--out", str(tmp_path)]) == 0
    assert (tmp_path / "calib-check.schema.json").read_text(encoding="utf-8") == render_schema()
    schema = json_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(_report_dict(5.0))
    assert schema["$id"].endswith("/calib-check.schema.json")
    assert "description" in schema["properties"]["poses"]


# --- Markdown report and number formats ------------------------------------------------------------------


def test_number_formats_use_true_minus_and_units() -> None:
    assert signed(-1.24, "deg") == "\N{MINUS SIGN}1.2°"
    assert signed(0.04, "deg") == "0.0°"
    assert signed(-0.04, "deg") == "0.0°"
    assert signed(2.0, "percent") == "+2.0\N{NO-BREAK SPACE}%"
    assert magnitude(-3.25, "deg") == "3.2°" or magnitude(-3.25, "deg") == "3.3°"
    assert threshold_text(3.0, "deg") == "3°"
    assert threshold_text(2.5, "percent") == "2.5\N{NO-BREAK SPACE}%"


def test_pose_targets_sign_joint_angles_but_not_the_gripper_opening() -> None:
    assert target_text(45.0, "deg") == "+45°"
    assert target_text(-30.0, "deg") == "\N{MINUS SIGN}30°"
    assert target_text(0.0, "deg") == "0°"
    assert target_text(-0.0, "deg") == "0°"  # no "−0°" from a negative zero
    assert target_text(12.5, "deg") == "+12.5°"
    assert target_text(50.0, "percent") == "50\N{NO-BREAK SPACE}%"
    assert target_text(0.0, "percent") == "0\N{NO-BREAK SPACE}%"


def test_markdown_for_a_failing_check_names_the_joint_and_the_commands() -> None:
    report = CalibCheckReport.model_validate(_report_dict(4.0))
    text = render_markdown(report)
    assert text.startswith("# Calibration check: ✕ fail\n")
    assert "**✕ fail**" in text
    assert "1 joint is at or above the threshold: shoulder_pan (4.0° in calibration1)." in text
    assert "lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=f" in text
    assert "lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=l" in text
    for heading in ("## Joints", "## Next step", "## Poses", "## Arms"):
        assert heading in text
    assert "tracking error" not in text
    assert text.endswith("</small>\n")


def test_the_recalibration_advice_is_to_sweep_to_both_stops() -> None:
    """Regression (S61): LeRobot's 0° is the middle of the swept range, not the pose held at the start."""
    text = " ".join(render_markdown(CalibCheckReport.model_validate(_report_dict(4.0))).split())
    assert "sweeping every joint firmly to both of its stops" in text
    assert "0° is the middle of the swept range" in text
    assert "exactly at the middle" not in text


def test_markdown_for_a_passing_check_says_nothing_to_fix() -> None:
    report = CalibCheckReport.model_validate(_report_dict(0.5))
    text = render_markdown(report)
    assert text.startswith("# Calibration check: ✓ pass\n")
    assert "Nothing to fix." in text
    assert "lerobot-calibrate" not in text
    assert summary_line(report).startswith("Every joint is within its threshold; the closest is shoulder_pan")


def test_markdown_shows_tracking_notes_and_escapes_pipes() -> None:
    data = _report_dict(4.0, lift=-3.5)
    data["mode"] = "active"
    data["poses"][0]["tracking_error"] = _values(0, 1.5, 0, 0, 0, 0)
    data["notes"] = ["a | b"]
    report = CalibCheckReport.model_validate(data)
    text = render_markdown(report)
    assert "active mode (the follower driving itself, leader matched)" in text
    assert "Follower tracking error" in text
    assert "- a \\| b" in text
    assert "2 joints are at or above the threshold" in summary_line(report)
