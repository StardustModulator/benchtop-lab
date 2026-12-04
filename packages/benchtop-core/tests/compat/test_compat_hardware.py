# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`connect_so101` and `SO101Arm` against an in-memory motor bus (never a real arm), plus the LeRobot facts
the hardware layer relies on."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchtop_core.compat import (
    SO101_MOTORS,
    ArmBackend,
    ArmRole,
    FakeSO101Bus,
    MotionNotAllowedError,
    SO101Arm,
    calibration_file,
    connect_so101,
)
from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from pathlib import Path

CALIBRATION = {
    motor: {"id": index, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
    for index, motor in enumerate(SO101_MOTORS, start=1)
}


@pytest.fixture
def calib_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "calibration"
    folder.mkdir()
    (folder / "arm.json").write_text(json.dumps(CALIBRATION), encoding="utf-8")
    return folder


def FAKE() -> ArmBackend:  # noqa: N802
    return FakeSO101Bus().backend()


def _open(bus: FakeSO101Bus, folder: Path, role: ArmRole = "follower", *, motion: bool = False) -> SO101Arm:
    return connect_so101(
        role, "/dev/fake", "arm", calibration_dir=folder, allow_motion=motion, backend=bus.backend()
    )


def test_read_only_arm_reads_positions_and_writes_nothing(calib_dir: Path) -> None:
    bus = FakeSO101Bus(pose=(10, -20, 30, -40, 50, 60), offsets=(1, 0, 0, 0, 0, -2))
    with connect_so101(
        "follower", "/dev/fake", "arm", calibration_dir=calib_dir, backend=bus.backend()
    ) as arm:
        assert arm.read_positions() == {
            "shoulder_pan.pos": 11.0,
            "shoulder_lift.pos": -20.0,
            "elbow_flex.pos": 30.0,
            "wrist_flex.pos": -40.0,
            "wrist_roll.pos": 50.0,
            "gripper.pos": 58.0,
        }
        assert list(arm.read_positions()) == [f"{motor}.pos" for motor in SO101_MOTORS]
        assert arm.calibration_matches()
        assert arm.torque_enabled() == dict.fromkeys(SO101_MOTORS, False)
        for attempt in (arm.hold, arm.release, lambda: arm.command(arm.read_positions())):
            with pytest.raises(MotionNotAllowedError, match="read-only") as excinfo:
                attempt()
            assert "--allow-motion" in excinfo.value.fix
    assert not bus.is_connected
    assert bus.writes == [], "a read-only arm must never write a register, not even on close"


def test_calibration_hash_identifies_the_file(calib_dir: Path) -> None:
    bus = FakeSO101Bus()
    arm = _open(bus, calib_dir, "leader")
    expected = hashlib.sha256((calib_dir / "arm.json").read_bytes()).hexdigest()
    assert arm.calibration_sha256 == expected
    assert arm.calibration_path == calib_dir / "arm.json"
    assert (arm.role, arm.port, arm.arm_id, arm.allow_motion) == ("leader", "/dev/fake", "arm", False)
    arm.close()
    arm.close()  # closing twice is harmless
    assert bus.writes == []


def test_mismatched_motor_calibration_is_reported(calib_dir: Path) -> None:
    bus = FakeSO101Bus(calibrated=False)
    with _open(bus, calib_dir, "leader") as arm:
        assert not arm.calibration_matches()


def test_motion_arm_holds_without_jumping_then_moves_and_releases(calib_dir: Path) -> None:
    bus = FakeSO101Bus(pose=(5, -60, 60, 35, 0, 30), offsets=(2, 0, 0, 0, 0, 0))
    arm = connect_so101(
        "follower", "p", "arm", calibration_dir=calib_dir, allow_motion=True, backend=bus.backend()
    )
    with pytest.raises(ValueError, match="hold"):
        arm.command(arm.read_positions())
    before = list(bus.pose)
    arm.hold()
    # The goal written before the torque comes on is where the arm already reads: nothing moves.
    assert bus.writes[0] == ("Goal_Position", dict(zip(SO101_MOTORS, [7.0, -60, 60, 35, 0, 30], strict=True)))
    assert [name for name, _ in bus.writes] == [
        "Goal_Position",
        "Torque_Enable",
        "Configure",
        "Torque_Enable",
    ]
    assert bus.writes[-1] == ("Torque_Enable", dict.fromkeys(SO101_MOTORS, 1.0))
    assert bus.pose == before
    target = dict(zip([f"{m}.pos" for m in SO101_MOTORS], [0.0, 0, 0, 0, 0, 50], strict=True))
    arm.command(target)
    assert arm.read_positions() == pytest.approx(target)
    with pytest.raises(ValueError, match=r"gripper\.pos"):
        arm.command({k: v for k, v in target.items() if k != "gripper.pos"})
    arm.release()
    assert bus.torque == dict.fromkeys(SO101_MOTORS, False)
    arm.close()
    assert not bus.is_connected


def test_motion_arm_turns_torque_off_on_close(calib_dir: Path) -> None:
    bus = FakeSO101Bus()
    arm = connect_so101(
        "follower", "p", "arm", calibration_dir=calib_dir, allow_motion=True, backend=bus.backend()
    )
    arm.hold()
    arm.close()
    assert bus.writes[-1] == ("Torque_Enable", dict.fromkeys(SO101_MOTORS, 0.0))


def test_leader_cannot_be_opened_for_motion(calib_dir: Path) -> None:
    bus = FakeSO101Bus()
    with pytest.raises(MotionNotAllowedError, match="Only the follower"):
        connect_so101(
            "leader", "p", "arm", calibration_dir=calib_dir, allow_motion=True, backend=bus.backend()
        )
    assert not bus.is_connected


def test_missing_calibration_file_names_the_calibrate_command(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="No calibration file") as excinfo:
        connect_so101(
            "follower", "/dev/ttyACM0", "f1", calibration_dir=tmp_path, backend=FakeSO101Bus().backend()
        )
    assert excinfo.value.fix == (
        "Calibrate it: lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=f1"
    )
    with pytest.raises(BenchtopError) as excinfo:
        connect_so101(
            "leader", "/dev/ttyACM1", "l1", calibration_dir=tmp_path, backend=FakeSO101Bus().backend()
        )
    assert "--teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=l1" in excinfo.value.fix


def test_empty_id_is_refused(calib_dir: Path) -> None:
    with pytest.raises(BenchtopError, match="needs an id"):
        connect_so101("follower", "p", "  ", calibration_dir=calib_dir, backend=FakeSO101Bus().backend())


@pytest.mark.parametrize(
    "error", [ConnectionError("no such port"), OSError(), RuntimeError("motor 3 missing")]
)
def test_connection_failures_become_actionable_errors(calib_dir: Path, error: Exception) -> None:
    bus = FakeSO101Bus(connect_error=error)
    with pytest.raises(BenchtopError, match="Cannot open the SO-101 follower on p") as excinfo:
        connect_so101("follower", "p", "arm", calibration_dir=calib_dir, backend=bus.backend())
    assert "lerobot-find-port" in excinfo.value.fix
    assert excinfo.value.__cause__ is error


def test_default_calibration_folder_is_lerobots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from lerobot.utils import constants

    monkeypatch.setattr(constants, "HF_LEROBOT_CALIBRATION", tmp_path)
    assert calibration_file("follower", "f") == tmp_path / "robots" / "so_follower" / "f.json"
    assert calibration_file("leader", "l") == tmp_path / "teleoperators" / "so_leader" / "l.json"
    assert calibration_file("leader", "l", tmp_path / "x") == tmp_path / "x" / "l.json"


def test_missing_motor_driver_says_how_to_install_it(
    calib_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lerobot.motors import motors_bus

    def missing(*_: object, **__: object) -> None:
        raise ImportError("'rustypot' is required but not installed")

    monkeypatch.setattr(motors_bus, "require_package", missing)
    for role in ("follower", "leader"):
        with pytest.raises(BenchtopError, match="motor driver is not installed") as excinfo:
            connect_so101(role, "p", "arm", calibration_dir=calib_dir)
        assert 'lerobot[feetech]>=0.7,<0.8"' in excinfo.value.fix


def test_fake_bus_validates_and_models_the_registers() -> None:
    with pytest.raises(ValueError, match="6 values"):
        FakeSO101Bus(pose=(1, 2))
    with pytest.raises(ValueError, match="rng"):
        FakeSO101Bus(noise=0.5)
    bus = FakeSO101Bus(noise=0.5, rng=np.random.default_rng(0), sag=(0, 1, 0, 0, 0, 0))
    with pytest.raises(RuntimeError, match="not connected"):
        bus.sync_read("Present_Position")
    bus.connect()
    with pytest.raises(RuntimeError, match="already"):
        bus.connect()
    assert set(bus.sync_read("Present_Position", "gripper")) == {"gripper"}
    with pytest.raises(KeyError, match="Homing_Offset"):
        bus.sync_read("Homing_Offset")
    bus.backend().configure()
    with pytest.raises(RuntimeError, match="torque is on"):
        bus.place((0,) * 6)
    bus.sync_write("Goal_Position", 10.0)
    assert bus.pose == [10.0, 9.0, 10.0, 10.0, 10.0, 10.0]
    bus.disable_torque("gripper")
    assert not bus.torque["gripper"]
    assert bus.torque["elbow_flex"]
    bus.disconnect(disable_torque=False)
    assert bus.torque["elbow_flex"]


def test_lerobot_bus_has_the_methods_benchtop_calls() -> None:
    """Contract: `SerialMotorsBus` keeps the signatures `MotorBus` describes (checked without hardware)."""
    from lerobot.motors import SerialMotorsBus
    from lerobot.robots.so_follower import SOFollower
    from lerobot.teleoperators.so_leader import SOLeader

    for name, keywords in {
        "connect": {"handshake"},
        "disconnect": {"disable_torque"},
        "sync_read": {"data_name", "motors", "normalize", "num_retry"},
        "sync_write": {"data_name", "values", "normalize", "num_retry"},
        "disable_torque": {"motors", "num_retry"},
    }.items():
        assert keywords <= set(inspect.signature(getattr(SerialMotorsBus, name)).parameters), name
    assert isinstance(inspect.getattr_static(SerialMotorsBus, "is_calibrated"), property)
    assert isinstance(inspect.getattr_static(SerialMotorsBus, "is_connected"), property)
    assert callable(SOFollower.configure)
    assert callable(SOLeader.configure)
    assert (SOFollower.name, SOLeader.name) == ("so_follower", "so_leader")
    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig

    for config in (
        SOFollowerRobotConfig,
        SOLeaderTeleopConfig,
    ):  # Benchtop passes use_degrees=True explicitly
        assert "use_degrees" in {field.name for field in dataclasses.fields(config)}


@pytest.mark.parametrize("text", ['{"shoulder_pan": {"id": 1}}', "not json"])
def test_damaged_calibration_file_says_to_recalibrate(calib_dir: Path, text: str) -> None:
    (calib_dir / "arm.json").write_text(text, encoding="utf-8")
    for role, flag in (("follower", "--robot.id=arm"), ("leader", "--teleop.id=arm")):
        with pytest.raises(BenchtopError, match="Cannot read the calibration file") as excinfo:
            connect_so101(role, "p", "arm", calibration_dir=calib_dir)  # type: ignore[arg-type]
        assert flag in excinfo.value.fix


def test_hold_refuses_an_arm_whose_torque_is_already_on(calib_dir: Path) -> None:
    bus = FakeSO101Bus(torque=True)
    arm = _open(bus, calib_dir, motion=True)
    with pytest.raises(BenchtopError, match="torque is already on") as excinfo:
        arm.hold()
    assert "unplug its power" in excinfo.value.fix
    arm.close()
    assert bus.writes == [], "a stiff arm is left as it was, not dropped"
    assert all(bus.torque.values())


def test_motion_arm_that_never_held_closes_without_writing(calib_dir: Path) -> None:
    bus = FakeSO101Bus()
    _open(bus, calib_dir, motion=True).close()
    assert bus.writes == []
    bus = FakeSO101Bus()
    arm = _open(bus, calib_dir, motion=True)
    arm.hold()
    arm.release()
    count = len(bus.writes)
    arm.close()
    assert len(bus.writes) == count, "already released: nothing more to write"


def test_a_failure_after_connecting_closes_the_port_without_writing(
    calib_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(SO101Arm, "__init__", broken)
    bus = FakeSO101Bus()
    with pytest.raises(OSError, match="disk"):
        _open(bus, calib_dir)
    assert not bus.is_connected
    assert bus.writes == []


def test_lerobot_arms_are_built_in_degrees(calib_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import lerobot.robots.so_follower as follower_module
    import lerobot.teleoperators.so_leader as leader_module

    seen: list[object] = []

    class Spy:
        def __init__(self, config: object) -> None:
            seen.append(config)
            self.bus = FakeSO101Bus()
            self.configure = self.bus.backend().configure

    monkeypatch.setattr(follower_module, "SOFollower", Spy)
    monkeypatch.setattr(leader_module, "SOLeader", Spy)
    for role in ("follower", "leader"):
        connect_so101(role, "p", "arm", calibration_dir=calib_dir).close()
    assert [getattr(config, "use_degrees", None) for config in seen] == [True, True]
