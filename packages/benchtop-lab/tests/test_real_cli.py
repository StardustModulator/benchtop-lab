# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real calib-check`: rehearsals, the hardware path on in-memory buses, errors and output."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from benchtop_core import compat
from benchtop_core.compat import SO101_MOTORS, FakeSO101Bus
from benchtop_lab.cli import app
from benchtop_real.calib import CalibCheckReport

if TYPE_CHECKING:
    from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
POSES = 7
ENTER_EVERY_POSE = "\n" * POSES


def _run(args: list[str], stdin: str = "") -> tuple[int, str]:
    result = CliRunner().invoke(app, ["real", *args], input=stdin, env={"NO_COLOR": "1", "COLUMNS": "120"})
    return result.exit_code, result.output


def _report(out: Path) -> CalibCheckReport:
    return CalibCheckReport.model_validate_json((out / "calib-check.json").read_text(encoding="utf-8"))


def test_help_lists_the_command_and_says_read_only() -> None:
    code, output = _run(["--help"])
    assert code == 0
    assert "calib-check" in output
    assert "read-only" in output
    code, output = _run(["calib-check", "--help"])
    assert code == 0
    for flag in ("--allow-motion", "--rehearse", "--follower-port", "--leader-id", "--threshold", "--out"):
        assert flag in output
    root = CliRunner().invoke(app, ["--help"], env={"NO_COLOR": "1"})
    assert " real " in root.output


def test_passive_rehearsal_writes_both_reports_and_fails_on_the_elbow(tmp_path: Path) -> None:
    code, output = _run(["calib-check", "--rehearse", "--out", str(tmp_path)], ENTER_EVERY_POSE)
    assert code == 1, output
    assert not ANSI.search(output)
    assert "read-only: nothing is written to either arm" in output
    assert "Pose 1 of 7 · calibration" in output
    assert "Targets (a guide only): shoulder_pan 0°, shoulder_lift 0°" in output
    assert "gripper 50\N{NO-BREAK SPACE}%" in output
    assert "✕ fail Calibration check · passive mode, 7 poses (rehearsal: simulated arms)" in output
    assert re.search(r"elbow_flex\s+\+4\.\d°\s+4\.\d°\s+3°\s+\S+\s+✕ fail", output)
    assert "Next: recalibrate the arm you trust less" in output
    report = _report(tmp_path)
    assert (report.mode, report.rehearsal, report.verdict) == ("passive", True, "fail")
    assert report.follower.port == "rehearsal"
    markdown = (tmp_path / "calib-check.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Calibration check: ✕ fail")
    assert (tmp_path / "rehearsal-calibration" / "rehearsal-follower.json").is_file()


def test_rehearsal_is_reproducible_and_a_looser_threshold_passes(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    _run(["calib-check", "--rehearse", "--out", str(first)], ENTER_EVERY_POSE)
    _run(["calib-check", "--rehearse", "--out", str(second)], ENTER_EVERY_POSE)
    assert _report(first).poses == _report(second).poses
    code, output = _run(
        ["calib-check", "--rehearse", "--threshold", "6", "--out", str(tmp_path / "c")], ENTER_EVERY_POSE
    )
    assert code == 0, output
    assert "✓ pass Calibration check" in output
    assert "Every joint is within its threshold" in output


def test_active_rehearsal_shows_the_checklist_and_parks(tmp_path: Path) -> None:
    stdin = "yes\n" + ENTER_EVERY_POSE + "\n"
    code, output = _run(["calib-check", "--rehearse", "--allow-motion", "--out", str(tmp_path)], stdin)
    assert code == 1, output
    assert "▲ Safety checklist: the follower will move" in output
    assert "emergency stop" in output
    assert "The follower is holding this pose. Move the leader by hand until it matches it." in output
    assert "▲ Hold the follower now" in output
    report = _report(tmp_path)
    assert report.mode == "active"
    assert all(item.tracking_error is not None for item in report.poses)


@pytest.mark.parametrize("answer", ["no\n", "", "YES please\n"])
def test_active_check_needs_an_explicit_yes(tmp_path: Path, answer: str) -> None:
    code, output = _run(["calib-check", "--rehearse", "--allow-motion", "--out", str(tmp_path)], answer)
    assert code == 2
    assert "safety checklist was not confirmed" in output
    assert "Pose 1" not in output
    assert not (tmp_path / "calib-check.json").exists()


@pytest.mark.parametrize(("stdin", "where"), [("\nq\n", "pose 2"), ("", "pose 1")])
def test_stopping_or_closing_input_stops_without_a_report(tmp_path: Path, stdin: str, where: str) -> None:
    code, output = _run(["calib-check", "--rehearse", "--out", str(tmp_path)], stdin)
    assert code == 2
    assert f"stopped at {where}" in output
    assert not (tmp_path / "calib-check.json").exists()


def test_ports_and_ids_are_required_without_rehearse(tmp_path: Path) -> None:
    code, output = _run(["calib-check", "--out", str(tmp_path)])
    assert code == 2
    assert "--follower-port is required." in output
    assert "benchtop real calib-check --rehearse" in output


def test_missing_calibration_file_names_the_calibrate_command(tmp_path: Path) -> None:
    args = [
        "calib-check",
        "--follower-port",
        "/dev/ttyACM0",
        "--follower-id",
        "f1",
        "--leader-port",
        "/dev/x",
    ]
    code, output = _run([*args, "--leader-id", "l1", "--follower-calibration-dir", str(tmp_path)])
    assert code == 2
    assert "No calibration file for the SO-101 follower 'f1'" in output
    assert "lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=f1" in output


def _hardware(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, leader_error: Exception | None = None
) -> dict[str, FakeSO101Bus]:
    """Route `connect_so101` to in-memory buses, as if two calibrated arms were plugged in."""
    calibration = {
        motor: {"id": i, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
        for i, motor in enumerate(SO101_MOTORS, start=1)
    }
    for name in ("f1", "l1"):
        (tmp_path / f"{name}.json").write_text(json.dumps(calibration), encoding="utf-8")
    buses = {"follower": FakeSO101Bus(), "leader": FakeSO101Bus(connect_error=leader_error)}
    real_connect = compat.connect_so101

    def connect(role: Any, port: str, arm_id: str, **kwargs: Any) -> compat.SO101Arm:
        kwargs["calibration_dir"] = tmp_path
        return real_connect(role, port, arm_id, backend=buses[role].backend(), **kwargs)

    monkeypatch.setattr(compat, "connect_so101", connect)
    return buses


HARDWARE_ARGS = ["calib-check", "--follower-port", "/dev/f", "--follower-id", "f1"]
HARDWARE_ARGS += ["--leader-port", "/dev/l", "--leader-id", "l1"]


def test_hardware_path_reads_both_arms_writes_nothing_and_closes_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    buses = _hardware(monkeypatch, tmp_path)
    monkeypatch.setattr("time.sleep", lambda _: None)
    out = tmp_path / "out"
    code, output = _run([*HARDWARE_ARGS, "--out", str(out)], ENTER_EVERY_POSE)
    assert code == 0, output
    assert "on your leader and follower (read-only" in output
    assert "✓ pass Calibration check · passive mode" in output
    report = _report(out)
    assert (report.follower.port, report.follower.id, report.rehearsal) == ("/dev/f", "f1", False)
    for bus in buses.values():
        assert bus.writes == []
        assert not bus.is_connected


def test_failed_leader_connection_closes_the_follower(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    buses = _hardware(monkeypatch, tmp_path, leader_error=ConnectionError("no such port"))
    code, output = _run([*HARDWARE_ARGS, "--out", str(tmp_path / "out")])
    assert code == 2
    assert "Cannot open the SO-101 leader on /dev/l." in output
    assert "lerobot-find-port" in output
    assert not buses["follower"].is_connected
    assert buses["follower"].writes == []


@pytest.mark.parametrize(
    ("error", "motion", "message"),
    [
        (KeyboardInterrupt(), False, "Nothing was written to either arm."),
        (KeyboardInterrupt(), True, "Any motion was stopped and the follower released."),
        (ConnectionError("Incorrect status packet"), False, "Lost contact with an arm"),
        (RuntimeError("motor 4 silent"), False, "Lost contact with an arm"),
    ],
)
def test_interruptions_and_lost_contact_exit_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: BaseException, motion: bool, message: str
) -> None:
    from benchtop_real import calib

    def broken(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr(calib, "run_calib_check", broken)
    flags = ["--allow-motion"] if motion else []
    code, output = _run(["calib-check", "--rehearse", *flags, "--out", str(tmp_path)])
    assert code == 2
    assert message in output
    assert "Traceback" not in output


def test_unwritable_out_fails_before_any_arm_is_read(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    code, output = _run(["calib-check", "--rehearse", "--out", str(blocker / "sub")])
    assert code == 2
    assert "Cannot write the report to" in output
    assert "Pose 1" not in output


def test_every_argument_is_checked_before_a_port_opens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    buses = _hardware(monkeypatch, tmp_path)
    args = ["calib-check", "--follower-port", "/dev/f", "--follower-id", "f1", "--leader-port", "x"]
    code, output = _run(args)
    assert code == 2
    assert "--leader-id is required." in output
    assert not buses["follower"].is_connected
    assert buses["follower"].reads == 0


def test_real_limits_and_schema_url_match_the_dataset_doctor() -> None:
    """benchtop_real may not import benchtop_data; the two must still agree."""
    from benchtop_data.schemas import SCHEMA_BASE_URL
    from benchtop_data.so101 import JOINT_RANGES
    from benchtop_real.calib import analysis
    from benchtop_real.calib.schema import SCHEMA_BASE_URL as REAL_SCHEMA_BASE_URL

    assert REAL_SCHEMA_BASE_URL == SCHEMA_BASE_URL
    for limits, doctor in zip(analysis.REAL_LIMITS, JOINT_RANGES, strict=True):
        assert doctor.name == f"{limits.joint}.pos"
        assert limits.unit == doctor.unit
        assert limits.low == pytest.approx(doctor.low, abs=0.02)
        assert limits.high == pytest.approx(doctor.high, abs=0.02)
