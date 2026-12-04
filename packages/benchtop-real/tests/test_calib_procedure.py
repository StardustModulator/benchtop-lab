# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The calibration check procedure against in-memory motor buses (never a real arm)."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_core.compat import SO101_MOTORS, FakeSO101Bus, SO101Arm, connect_so101
from benchtop_core.errors import BenchtopError
from benchtop_real.calib import (
    REFERENCE_POSES,
    SAFETY_CHECKLIST,
    CheckSettings,
    CheckStoppedError,
    MotionStoppedError,
    PoseStep,
    RehearsalOperator,
    Thresholds,
    open_rehearsal,
    run_calib_check,
)
from benchtop_real.calib.rehearsal import FOLLOWER_OFFSETS, REST_POSE, SAG

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    Pair = Callable[..., tuple[SO101Arm, SO101Arm]]

ELBOW = SO101_MOTORS.index("elbow_flex")


@pytest.fixture
def calib_dir(tmp_path: Path) -> Path:
    calibration = {
        motor: {"id": index, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
        for index, motor in enumerate(SO101_MOTORS, start=1)
    }
    for name in ("follower", "leader"):
        (tmp_path / f"{name}.json").write_text(json.dumps(calibration), encoding="utf-8")
    return tmp_path


@pytest.fixture
def open_pair(calib_dir: Path) -> Callable[..., tuple[SO101Arm, SO101Arm]]:
    def _open(
        follower: FakeSO101Bus, leader: FakeSO101Bus, *, motion: bool = False
    ) -> tuple[SO101Arm, SO101Arm]:
        return (
            connect_so101(
                "follower",
                "/dev/f",
                "follower",
                calibration_dir=calib_dir,
                allow_motion=motion,
                backend=follower.backend(),
            ),
            connect_so101("leader", "/dev/l", "leader", calibration_dir=calib_dir, backend=leader.backend()),
        )

    return _open


def no_sleep(_: float) -> None:
    """Tests never wait."""


@dataclass
class ScriptedOperator:
    """Says yes to everything (unless told otherwise) and records what it was asked."""

    confirm: bool = True
    stop_at: int | None = None
    on_pose: Callable[[PoseStep], None] | None = None
    events: list[str] = field(default_factory=list)
    steps: list[PoseStep] = field(default_factory=list)
    checklist_items: list[str] = field(default_factory=list)

    def checklist(self, items: Sequence[str]) -> bool:
        self.events.append("checklist")
        self.checklist_items.extend(items)
        return self.confirm

    def pose(self, step: PoseStep) -> bool:
        self.events.append(f"pose {step.index}.{step.attempt}")
        self.steps.append(step)
        if self.stop_at is not None and step.index == self.stop_at:
            return False
        if self.on_pose is not None:
            self.on_pose(step)
        return True

    def support_arm(self) -> None:
        self.events.append("support")


def _hands(follower: FakeSO101Bus, leader: FakeSO101Bus) -> Callable[[PoseStep], None]:
    """A person who puts both arms exactly in each pose (passive) or matches the leader (active)."""

    def place(step: PoseStep) -> None:
        if step.mode == "passive":
            follower.place(step.pose.target)
            leader.place(step.pose.target)
        else:
            leader.place(follower.pose)

    return place


def test_passive_rehearsal_finds_the_planted_elbow_offset_and_writes_nothing(tmp_path: Path) -> None:
    follower, leader, rehearsal = open_rehearsal(tmp_path, allow_motion=False, seed=3)
    person = ScriptedOperator()
    report = run_calib_check(
        follower, leader, RehearsalOperator(person, rehearsal), rehearsal=True, sleep=no_sleep
    )
    follower.close()
    leader.close()
    assert report.mode == "passive"
    assert report.rehearsal
    assert report.verdict == "fail"
    assert [result.joint for result in report.failing] == ["elbow_flex"]
    elbow = report.joints[ELBOW]
    assert elbow.mean_offset == pytest.approx(FOLLOWER_OFFSETS[ELBOW] - 0.2, abs=0.4)
    assert [step.index for step in person.steps] == list(range(1, len(REFERENCE_POSES) + 1))
    assert {step.mode for step in person.steps} == {"passive"}
    assert "checklist" not in person.events
    assert "support" not in person.events
    assert rehearsal.follower_bus.writes == []
    assert rehearsal.leader_bus.writes == []
    assert report.follower.calibration_sha256 == follower.calibration_sha256


def test_matching_calibrations_pass(open_pair: Pair) -> None:
    follower_bus, leader_bus = FakeSO101Bus(), FakeSO101Bus()
    follower, leader = open_pair(follower_bus, leader_bus)
    person = ScriptedOperator(on_pose=_hands(follower_bus, leader_bus))
    report = run_calib_check(follower, leader, person, sleep=no_sleep)
    assert report.verdict == "pass"
    assert all(result.max_abs_offset == 0 for result in report.joints)
    assert report.notes == []
    assert all(item.attempts == 1 and item.tracking_error is None for item in report.poses)


@pytest.mark.parametrize(("offset", "status"), [(2.99, "pass"), (3.0, "fail"), (-3.5, "fail")])
def test_threshold_is_strict(open_pair: Pair, offset: float, status: str) -> None:
    follower_bus = FakeSO101Bus(offsets=(0, offset, 0, 0, 0, 0))
    leader_bus = FakeSO101Bus()
    follower, leader = open_pair(follower_bus, leader_bus)
    report = run_calib_check(
        follower, leader, ScriptedOperator(on_pose=_hands(follower_bus, leader_bus)), sleep=no_sleep
    )
    assert report.joints[1].status == status
    assert report.verdict == status


def test_gripper_uses_its_own_threshold(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(offsets=(0, 0, 0, 0, 0, 4.0))
    leader_bus = FakeSO101Bus()
    follower, leader = open_pair(follower_bus, leader_bus)
    person = ScriptedOperator(on_pose=_hands(follower_bus, leader_bus))
    assert run_calib_check(follower, leader, person, sleep=no_sleep).verdict == "pass"
    follower_bus.place((0,) * 6)
    strict = CheckSettings(thresholds=Thresholds(gripper=4.0))
    assert run_calib_check(follower, leader, person, strict, sleep=no_sleep).failing[0].joint == "gripper"


def test_moving_arms_are_asked_again_then_read(open_pair: Pair) -> None:
    rng = np.random.default_rng(0)
    follower_bus = FakeSO101Bus(noise=3.0, rng=rng)  # a hand still shaking
    leader_bus = FakeSO101Bus()
    follower, leader = open_pair(follower_bus, leader_bus)

    def steady(step: PoseStep) -> None:
        _hands(follower_bus, leader_bus)(step)
        if step.attempt == 2:
            follower_bus.noise = 0.0

    person = ScriptedOperator(on_pose=steady)
    settings = CheckSettings(poses=REFERENCE_POSES[:1])
    report = run_calib_check(follower, leader, person, settings, sleep=no_sleep)
    assert person.events == ["pose 1.1", "pose 1.2"]
    assert person.steps[0].problem is None
    assert person.steps[1].problem is not None
    assert "moved during the reading" in person.steps[1].problem
    assert report.poses[0].attempts == 2
    assert report.poses[0].spread == 0


def test_arms_that_never_keep_still_stop_the_check(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(noise=3.0, rng=np.random.default_rng(1))
    follower, leader = open_pair(follower_bus, FakeSO101Bus())
    person = ScriptedOperator()
    with pytest.raises(CheckStoppedError, match="never stayed still") as excinfo:
        run_calib_check(follower, leader, person, CheckSettings(max_attempts=2), sleep=no_sleep)
    assert "moved during the reading" in excinfo.value.cause
    assert person.events == ["pose 1.1", "pose 1.2"]


def test_person_can_stop_the_passive_check(open_pair: Pair) -> None:
    follower_bus, leader_bus = FakeSO101Bus(), FakeSO101Bus()
    follower, leader = open_pair(follower_bus, leader_bus)
    with pytest.raises(CheckStoppedError, match="stopped at pose 3"):
        run_calib_check(follower, leader, ScriptedOperator(stop_at=3), sleep=no_sleep)
    assert follower_bus.writes == leader_bus.writes == []


@pytest.mark.parametrize("arm", ["follower", "leader"])
def test_mismatched_motor_calibration_refuses_to_start(open_pair: Pair, arm: str) -> None:
    buses = {"follower": FakeSO101Bus(), "leader": FakeSO101Bus()}
    buses[arm].calibrated = False
    follower, leader = open_pair(buses["follower"], buses["leader"])
    person = ScriptedOperator()
    with pytest.raises(BenchtopError, match=f"The {arm} '{arm}' holds a different calibration") as excinfo:
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert excinfo.value.fix.startswith("Calibrate it again: lerobot-calibrate")
    assert person.events == []


def test_stiff_leader_refuses_to_start(open_pair: Pair) -> None:
    follower, leader = open_pair(FakeSO101Bus(), FakeSO101Bus(torque=True))
    with pytest.raises(BenchtopError, match="leader's torque is on") as excinfo:
        run_calib_check(follower, leader, ScriptedOperator(), sleep=no_sleep)
    assert "Unplug the leader's power" in excinfo.value.fix


def test_stiff_follower_refuses_the_passive_check_without_touching_its_torque(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(torque=True)
    follower, leader = open_pair(follower_bus, FakeSO101Bus())
    with pytest.raises(BenchtopError, match="follower's torque is on") as excinfo:
        run_calib_check(follower, leader, ScriptedOperator(), sleep=no_sleep)
    assert "unplug its power" in excinfo.value.fix
    follower.close()
    assert follower_bus.writes == []
    assert all(follower_bus.torque.values())


def test_leader_opened_for_motion_is_refused(open_pair: Pair, calib_dir: Path) -> None:
    follower, _ = open_pair(FakeSO101Bus(), FakeSO101Bus())
    bus = FakeSO101Bus()
    bus.connect()
    leader = SO101Arm(
        role="leader",
        port="p",
        arm_id="leader",
        calibration_path=calib_dir / "leader.json",
        backend=bus.backend(),
        allow_motion=True,
    )
    with pytest.raises(ValueError, match="read-only"):
        run_calib_check(follower, leader, ScriptedOperator(), sleep=no_sleep)


def test_declined_checklist_never_moves_the_follower(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, FakeSO101Bus(), motion=True)
    person = ScriptedOperator(confirm=False)
    with pytest.raises(CheckStoppedError, match="safety checklist was not confirmed"):
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert person.events == ["checklist"]
    assert person.checklist_items == list(SAFETY_CHECKLIST)
    assert follower_bus.writes == []


def _goal_writes(bus: FakeSO101Bus) -> list[list[float]]:
    return [
        [values[motor] for motor in SO101_MOTORS] for name, values in bus.writes if name == "Goal_Position"
    ]


def test_active_check_moves_slowly_measures_and_parks_where_it_started(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE, offsets=(0, 0, 2.0, 0, 0, 0), sag=SAG)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)
    person = ScriptedOperator(on_pose=_hands(follower_bus, leader_bus))
    settings = CheckSettings(speed=30.0, fps=30.0)
    report = run_calib_check(follower, leader, person, settings, sleep=no_sleep)

    assert report.mode == "active"
    assert person.events[0] == "checklist"
    assert person.events[-1] == "support"
    assert {step.mode for step in person.steps} == {"active"}
    # Measured offset is the calibration difference; the tracking error is the sag, not counted.
    assert report.joints[ELBOW].mean_offset == pytest.approx(2.0)
    assert report.verdict == "pass"
    for item in report.poses:
        assert item.tracking_error == pytest.approx(dict(zip(SO101_MOTORS, SAG, strict=True)))
    goals = _goal_writes(follower_bus)
    start = [value + offset for value, offset in zip(REST_POSE, (0, 0, 2.0, 0, 0, 0), strict=True)]
    assert goals[0] == pytest.approx(start), "the first goal is where the arm already is"
    steps = [max(abs(b - a) for a, b in zip(g0, g1, strict=True)) for g0, g1 in itertools.pairwise(goals)]
    assert max(steps) <= 1.0 + 1e-9, "never faster than speed / fps"
    assert goals[-1] == pytest.approx(start), "drives back to where it started"
    assert follower_bus.writes[-1][0] == "Torque_Enable"
    assert not any(follower_bus.torque.values()), "released at the end"
    assert leader_bus.writes == []


def test_active_check_parks_when_the_person_stops(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)
    person = ScriptedOperator(stop_at=2, on_pose=_hands(follower_bus, leader_bus))
    with pytest.raises(CheckStoppedError):
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert _goal_writes(follower_bus)[-1] == pytest.approx(list(REST_POSE))
    assert person.events[-1] == "support"
    assert not any(follower_bus.torque.values())


class _BlockedBus(FakeSO101Bus):
    """A follower whose elbow hits something past 20°."""

    def sync_write(self, data_name: str, values: float | dict[str, float], **kwargs: object) -> None:
        super().sync_write(data_name, values, **kwargs)  # type: ignore[arg-type]
        self.pose[ELBOW] = min(self.pose[ELBOW], 20.0)


def test_a_blocked_follower_stops_holds_and_is_released(open_pair: Pair) -> None:
    follower_bus = _BlockedBus(pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)
    person = ScriptedOperator(on_pose=_hands(follower_bus, leader_bus))
    with pytest.raises(MotionStoppedError, match="elbow_flex is") as excinfo:
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert "passive" in excinfo.value.fix
    held = _goal_writes(follower_bus)[-1]
    assert held[ELBOW] == pytest.approx(20.0), "held where it stopped, not driven further"
    assert person.events == ["checklist", "support"]
    assert not any(follower_bus.torque.values())


def test_a_stall_on_the_way_back_holds_instead(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)

    def block_on_return(step: PoseStep) -> None:
        _hands(follower_bus, leader_bus)(step)
        follower_bus.sag = [0.0, 0.0, 30.0, 0.0, 0.0, 0.0]  # from now on the elbow falls far behind

    person = ScriptedOperator(on_pose=block_on_return)
    settings = CheckSettings(poses=REFERENCE_POSES[:1])
    report = run_calib_check(follower, leader, person, settings, sleep=no_sleep)
    assert len(report.poses) == 1, "the measurement stands; only the way back was cut short"
    held = _goal_writes(follower_bus)[-1]
    assert held[ELBOW] != pytest.approx(REST_POSE[ELBOW]), "held where it stalled, not driven on to rest"
    assert person.events[-1] == "support"
    assert not any(follower_bus.torque.values())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"poses": ()}, "at least one pose"),
        ({"samples": 0}, "samples"),
        ({"fps": 0.0, "stall": -1.0}, "fps, stall"),
        ({"settle_seconds": -0.1}, "settle_seconds"),
        ({"speed": 30.0, "fps": 10.0}, "exceeds 1"),
    ],
)
def test_settings_are_validated(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CheckSettings(**kwargs)  # type: ignore[arg-type]


class _InterruptedBus(FakeSO101Bus):
    """Ctrl-C arrives during the n-th goal write after the hold."""

    def __init__(self, at: int, error: BaseException, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.at = at
        self.error: BaseException | None = error
        self.goals = 0

    def sync_write(self, data_name: str, values: float | dict[str, float], **kwargs: Any) -> None:
        super().sync_write(data_name, values, **kwargs)
        if data_name == "Goal_Position":
            self.goals += 1
            if self.goals == self.at and self.error is not None:
                error, self.error = self.error, None
                raise error


def _max_step(bus: FakeSO101Bus) -> float:
    goals = _goal_writes(bus)
    return max(max(abs(b - a) for a, b in zip(g0, g1, strict=True)) for g0, g1 in itertools.pairwise(goals))


@pytest.mark.parametrize("at", [2, 40, 130])
def test_ctrl_c_mid_drive_parks_from_the_last_goal_without_a_jump(open_pair: Pair, at: int) -> None:
    follower_bus = _InterruptedBus(at, KeyboardInterrupt(), pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)
    person = ScriptedOperator(on_pose=_hands(follower_bus, leader_bus))
    with pytest.raises(KeyboardInterrupt):
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert _max_step(follower_bus) <= 1.0 + 1e-9, "no goal ever jumps, the park included"
    assert _goal_writes(follower_bus)[-1] == pytest.approx(list(REST_POSE))
    assert person.events[-1] == "support"
    assert not any(follower_bus.torque.values())


@pytest.mark.parametrize("error", [KeyboardInterrupt(), ConnectionError("cable")])
def test_trouble_on_the_way_back_holds_then_releases(open_pair: Pair, error: BaseException) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)
    hands = _hands(follower_bus, leader_bus)
    settings = CheckSettings(poses=REFERENCE_POSES[:1])

    def arm_trouble(step: PoseStep) -> None:
        hands(step)
        follower_bus.__class__ = _InterruptedBus
        follower_bus.at, follower_bus.error, follower_bus.goals = 5, error, 0  # type: ignore[attr-defined]

    person = ScriptedOperator(on_pose=arm_trouble)
    report = run_calib_check(follower, leader, person, settings, sleep=no_sleep)
    assert len(report.poses) == 1
    assert _max_step(follower_bus) <= 1.0 + 1e-9
    assert person.events[-1] == "support"
    assert not any(follower_bus.torque.values())


def test_release_happens_even_if_the_support_prompt_is_interrupted(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)

    class Impatient(ScriptedOperator):
        def support_arm(self) -> None:
            raise KeyboardInterrupt

    person = Impatient(on_pose=_hands(follower_bus, leader_bus))
    with pytest.raises(KeyboardInterrupt):
        run_calib_check(follower, leader, person, CheckSettings(poses=REFERENCE_POSES[:1]), sleep=no_sleep)
    assert not any(follower_bus.torque.values())


def test_active_check_refuses_a_stiff_follower_before_the_checklist(open_pair: Pair) -> None:
    follower_bus = FakeSO101Bus(pose=REST_POSE, torque=True)
    follower, leader = open_pair(follower_bus, FakeSO101Bus(pose=REST_POSE), motion=True)
    person = ScriptedOperator()
    with pytest.raises(BenchtopError, match="configured safely"):
        run_calib_check(follower, leader, person, sleep=no_sleep)
    follower.close()
    assert person.events == []
    assert follower_bus.writes == [], "left stiff, not dropped"


@pytest.mark.parametrize("start", [(0, -50, 90, 60, 0, 0), (0, -95, 50, 60, 0, 0), (0, 0, 0, 0, 0, 50)])
def test_active_check_moves_only_from_a_folded_start(open_pair: Pair, start: tuple[float, ...]) -> None:
    follower_bus = FakeSO101Bus(pose=start)
    follower, leader = open_pair(follower_bus, FakeSO101Bus(pose=start), motion=True)
    person = ScriptedOperator()
    with pytest.raises(BenchtopError, match="does not start folded") as excinfo:
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert "Fold the follower" in excinfo.value.fix
    assert person.events == [], "refused before the checklist"
    assert follower_bus.writes == []


class _FailingConfigureBus(FakeSO101Bus):
    """`configure()` turns the torque back on, then Ctrl-C arrives (LeRobot's torque_disabled() finally)."""

    def _configure(self) -> None:
        super()._configure()
        raise KeyboardInterrupt


def test_ctrl_c_inside_hold_still_asks_for_support_then_releases(open_pair: Pair) -> None:
    follower_bus = _FailingConfigureBus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, FakeSO101Bus(pose=REST_POSE), motion=True)
    person = ScriptedOperator()
    with pytest.raises(KeyboardInterrupt):
        run_calib_check(follower, leader, person, sleep=no_sleep)
    assert person.events == ["checklist", "support"]
    assert not any(follower_bus.torque.values())
    assert _max_step(follower_bus) <= 1.0 + 1e-9, "held where it was, not driven"


class _NoReleaseBus(_BlockedBus):
    """The cable comes out once the torque is on: releasing fails."""

    armed = False

    def _configure(self) -> None:
        super()._configure()
        self.armed = True

    def disable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        if self.armed:
            raise ConnectionError("cable pulled")
        super().disable_torque(motors, num_retry)


def test_trouble_while_parking_does_not_hide_the_first_error(open_pair: Pair) -> None:
    follower_bus = _NoReleaseBus(pose=REST_POSE)
    leader_bus = FakeSO101Bus(pose=REST_POSE)
    follower, leader = open_pair(follower_bus, leader_bus, motion=True)
    with pytest.raises(MotionStoppedError, match="elbow_flex") as excinfo:
        run_calib_check(follower, leader, ScriptedOperator(), sleep=no_sleep)
    assert any("cable pulled" in note for note in excinfo.value.__notes__)
