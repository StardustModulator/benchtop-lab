# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Each clinic case carries exactly its fault, and nothing else differs from its clean variant.

Every case is compared with the clean variant recorded from the same seeds, so each test is both the positive
check (the fault is there, with its size) and the adversarial one (every other number is untouched).
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE
from benchtop_data.synthetic import SUCCESS
from benchtop_lab.clinic import FAULTS, AssignedCase
from benchtop_lab.clinic import build as build_module
from benchtop_lab.clinic import record as record_module
from benchtop_lab.clinic.build import (
    CALIBRATION_JOINTS,
    OFFSET_DEG,
    VISION_IMAGE_SIZE,
    BuiltCase,
    build_case,
    dataset_digest,
)
from benchtop_lab.clinic.deploy import VISION_PERTURBATION, conditions
from benchtop_lab.clinic.record import TRACKER, place_names, rest_tracker
from benchtop_sim import BenchtopEnv, EnvConfig, so101_chain
from benchtop_sim.kinematics import arm_radians
from benchtop_sim.tasks import make_task

EPISODES = 2
FIRST_SEED = 5_000
STATE_FAULTS = tuple(fault for fault in FAULTS if not FAULTS[fault].vision)

type Arrays = list[np.ndarray[Any, np.dtype[np.float64]]]


def _case(fault: str, label: str = "case-2", seed: int = 11) -> AssignedCase:
    return AssignedCase(label, int(label[-1]), FAULTS[fault], seed, FAULTS[fault].vision, FIRST_SEED)


@pytest.fixture(scope="module")
def built() -> dict[str, BuiltCase]:
    cases = {fault: build_case(_case(fault), EPISODES) for fault in STATE_FAULTS}
    cases["clean"] = build_case(_case("calibration-offset"), EPISODES, clean=True)
    cases["clean-leader"] = build_case(_case("leader-in-view"), EPISODES, clean=True)
    return cases


def _values(case: BuiltCase, name: str) -> Arrays:
    assert case.dataset is not None
    return [np.asarray(episode.values[name]) for episode in case.dataset.episodes]


def _same(case: BuiltCase, clean: BuiltCase, *names: str) -> None:
    for name in names:
        for mine, theirs in zip(_values(case, name), _values(clean, name), strict=True):
            np.testing.assert_array_equal(mine, theirs, err_msg=name)


def test_the_clean_variant_has_no_fault_and_fresh_statistics(built: dict[str, BuiltCase]) -> None:
    clean = built["clean"]
    assert clean.clean
    assert not clean.planted
    assert clean.dataset is not None
    assert clean.dataset.stats is None  # LeRobot's writer computes them
    assert clean.dataset.fps == 30.0
    assert len(clean.dataset.episodes) == EPISODES
    for success in _values(clean, SUCCESS):
        assert success[-1, 0] == 1.0
        assert not success[:-1].any()  # episodes end on their first success


@pytest.mark.parametrize("fault", STATE_FAULTS)
def test_a_case_and_its_clean_variant_come_from_the_same_seeds(
    fault: str, built: dict[str, BuiltCase]
) -> None:
    case, clean = built[fault], built["clean"]
    assert case.recording is not None
    assert clean.recording is not None
    assert case.recording.seeds == clean.recording.seeds
    assert all(FIRST_SEED <= seed < FIRST_SEED + 2 * EPISODES + 10 for seed in case.recording.seeds)
    assert case.dataset is not None
    assert clean.dataset is not None
    if fault != "mixed-strategies":  # its rest poses are measured on a wrist that turns from the first frame
        assert case.dataset.calibration_reference == clean.dataset.calibration_reference


def test_calibration_offset_shifts_one_joint_by_15_degrees(built: dict[str, BuiltCase]) -> None:
    case, clean = built["calibration-offset"], built["clean"]
    joint, offset = case.planted["joint"], case.planted["offset_deg"]
    assert joint in CALIBRATION_JOINTS
    assert abs(float(offset)) == OFFSET_DEG
    column = ("shoulder_pan", *CALIBRATION_JOINTS).index(str(joint))
    for name in (STATE, ACTION):
        for mine, theirs in zip(_values(case, name), _values(clean, name), strict=True):
            np.testing.assert_allclose(mine[:, column] - theirs[:, column], float(offset))
            np.testing.assert_array_equal(np.delete(mine, column, axis=1), np.delete(theirs, column, axis=1))
    _same(case, clean, ENVIRONMENT_STATE, SUCCESS)


def test_calibration_draws_cover_every_joint_and_both_signs(built: dict[str, BuiltCase]) -> None:
    clean = built["clean"].dataset
    assert clean is not None
    draws = {
        (str(planted["joint"]), float(planted["offset_deg"]) > 0)
        for seed in range(40)
        for _, planted in [build_module._plant("calibration-offset", clean, np.random.default_rng(seed))]
    }
    assert draws == {(joint, up) for joint in CALIBRATION_JOINTS for up in (True, False)}


def test_wrong_fps_keeps_every_other_frame_and_still_says_30(built: dict[str, BuiltCase]) -> None:
    case, clean = built["wrong-fps"], built["clean"]
    assert case.dataset is not None
    assert case.dataset.fps == 30.0
    for name in (STATE, ACTION, ENVIRONMENT_STATE):
        for mine, theirs in zip(_values(case, name), _values(clean, name), strict=True):
            np.testing.assert_array_equal(mine, theirs[::2])
    for episode in case.dataset.episodes:
        assert episode.timestamp is not None
        np.testing.assert_allclose(np.diff(episode.timestamp), 1 / 30)  # self-consistent: D2 cannot see it
    for success in _values(case, SUCCESS):
        assert success[-1, 0] == 1.0
        assert not success[:-1].any()


def test_stale_stats_describe_radians_and_a_0_to_1_gripper(built: dict[str, BuiltCase]) -> None:
    case, clean = built["stale-stats"], built["clean"]
    _same(case, clean, STATE, ACTION, ENVIRONMENT_STATE, SUCCESS)
    assert case.dataset is not None
    assert case.dataset.stats is not None
    actual = np.concatenate(_values(case, STATE))
    scale = np.array([np.pi / 180] * 5 + [0.01])
    np.testing.assert_allclose(case.dataset.stats[STATE]["mean"], actual.mean(axis=0) * scale, rtol=1e-6)
    np.testing.assert_allclose(case.dataset.stats[STATE]["max"], actual.max(axis=0) * scale, rtol=1e-6)
    places = np.concatenate(_values(case, ENVIRONMENT_STATE))
    np.testing.assert_allclose(case.dataset.stats[ENVIRONMENT_STATE]["mean"], places.mean(axis=0), rtol=1e-6)
    assert dataset_digest(case.dataset) == dataset_digest(clean.dataset)  # type: ignore[arg-type]


def test_action_lag_logs_every_action_6_frames_late(built: dict[str, BuiltCase]) -> None:
    case, clean = built["action-lag"], built["clean"]
    _same(case, clean, STATE, ENVIRONMENT_STATE, SUCCESS)
    for mine, theirs in zip(_values(case, ACTION), _values(clean, ACTION), strict=True):
        np.testing.assert_array_equal(mine[6:], theirs[:-6])
        np.testing.assert_array_equal(mine[:6], np.repeat(theirs[:1], 6, axis=0))


def test_idle_start_adds_1_5_to_3_seconds_of_standing_still(built: dict[str, BuiltCase]) -> None:
    case, clean = built["idle-start"], built["clean"]
    waits = []
    for name in (STATE, ACTION, ENVIRONMENT_STATE):
        for mine, theirs in zip(_values(case, name), _values(clean, name), strict=True):
            wait = len(mine) - len(theirs)
            waits.append(wait)
            assert 45 <= wait <= 90
            np.testing.assert_array_equal(mine[wait:], theirs)  # nothing cut off the end
            np.testing.assert_array_equal(mine[:wait], np.repeat(theirs[:1], wait, axis=0))
    assert case.planted["idle_frames_min"] == min(waits)
    assert case.planted["idle_frames_max"] == max(waits)


def test_flipped_gripper_reverses_only_the_gripper(built: dict[str, BuiltCase]) -> None:
    case, clean = built["flipped-gripper"], built["clean"]
    for name in (STATE, ACTION):
        for mine, theirs in zip(_values(case, name), _values(clean, name), strict=True):
            np.testing.assert_allclose(mine[:, 5], 100.0 - theirs[:, 5])
            np.testing.assert_array_equal(mine[:, :5], theirs[:, :5])
    _same(case, clean, ENVIRONMENT_STATE, SUCCESS)


def test_mixed_strategies_turn_the_wrist_a_quarter_turn_on_odd_seeds(built: dict[str, BuiltCase]) -> None:
    case, clean = built["mixed-strategies"], built["clean"]
    assert case.recording is not None
    seeds = case.recording.seeds
    assert {seed % 2 for seed in seeds} == {0, 1}  # both strategies are in the data
    for seed, mine, theirs in zip(seeds, _values(case, ACTION), _values(clean, ACTION), strict=True):
        if seed % 2 == 0:
            np.testing.assert_array_equal(mine, theirs)  # the usual strategy, same seed
            continue
        # the wrist roll on the way to the grasp: a quarter turn apart either way (the cube is symmetric)
        turn = abs(mine[len(mine) // 4, 4] - theirs[len(theirs) // 4, 4]) % 180.0
        assert 60.0 <= turn <= 120.0, turn


def test_leader_in_view_tracks_the_leader_while_recording(built: dict[str, BuiltCase]) -> None:
    case, clean = built["leader-in-view"], built["clean-leader"]
    assert case.deployment.environment_state == (*place_names(), *TRACKER)
    assert clean.deployment.environment_state == case.deployment.environment_state
    env = BenchtopEnv(make_task("pick_place"), EnvConfig(cameras=()))
    chain = so101_chain(env.model)
    env.close()
    for places, action in zip(_values(case, ENVIRONMENT_STATE), _values(case, ACTION), strict=True):
        np.testing.assert_allclose(places[:, 14:], chain.fk_batch(arm_radians(action))[0], atol=1e-9)
        assert np.ptp(places[:, 14:], axis=0).max() > 0.05  # it follows the arm across the table
    for places in _values(clean, ENVIRONMENT_STATE):
        np.testing.assert_array_equal(places[:, 14:], np.tile(rest_tracker(), (len(places), 1)))
    assert case.hidden.appended == clean.hidden.appended == rest_tracker()
    _same(case, clean, STATE, ACTION, SUCCESS)


def test_every_state_case_has_the_same_columns_and_only_one_tracker_moves(
    built: dict[str, BuiltCase],
) -> None:
    # a case whose columns differed from the others would give its fault away without opening the data
    for fault in STATE_FAULTS:
        assert built[fault].deployment.environment_state == (*place_names(), *TRACKER)
        assert built[fault].deployment.cameras == ()
        assert built[fault].hidden == conditions(_case(fault)) == conditions(_case(fault), clean=True)
        moves = any(
            np.ptp(places[:, 14:], axis=0).max() > 0 for places in _values(built[fault], ENVIRONMENT_STATE)
        )
        assert moves == (fault == "leader-in-view"), fault
    assert place_names() == built["clean"].recording.place_names  # type: ignore[union-attr]


def test_every_state_fault_changes_the_data_it_says_it_does(built: dict[str, BuiltCase]) -> None:
    clean = built["clean"].dataset
    assert clean is not None
    for fault in STATE_FAULTS:
        dataset = built[fault].dataset
        assert dataset is not None
        assert built[fault].planted, fault
        changed = dataset_digest(dataset) != dataset_digest(clean)
        assert changed == (fault != "stale-stats"), fault  # stale statistics leave every frame alone


def test_building_twice_gives_identical_data(built: dict[str, BuiltCase]) -> None:
    again = build_case(_case("idle-start"), EPISODES)
    assert again.dataset is not None
    assert dataset_digest(again.dataset) == dataset_digest(built["idle-start"].dataset)  # type: ignore[arg-type]
    assert again.planted == built["idle-start"].planted


def test_another_case_label_draws_differently(built: dict[str, BuiltCase]) -> None:
    other = build_case(replace(_case("idle-start"), label="case-3", number=3), EPISODES)
    assert other.planted != built["idle-start"].planted  # same seeds here, but its own idle lengths


@pytest.mark.parametrize("clean", [False, True])
def test_the_vision_case_is_filmed_later_and_knocks_the_camera_at_deployment(clean: bool) -> None:
    case = build_case(_case("camera-moved"), EPISODES, clean=clean)
    assert case.dataset is None
    assert case.recording is None
    assert case.deployment.cameras == ("front",)
    assert case.deployment.image_size == VISION_IMAGE_SIZE
    assert case.deployment.environment_state == ()  # pictures and joints only: the camera must matter
    assert case.hidden.perturbation == (None if clean else VISION_PERTURBATION)
    assert dict(case.planted) == ({} if clean else {"perturbation": VISION_PERTURBATION})


def test_too_few_episodes_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2 episodes"):
        build_case(_case("idle-start"), 1)


def test_an_unknown_dataset_fault_is_refused(built: dict[str, BuiltCase]) -> None:
    clean = built["clean"].dataset
    assert clean is not None
    with pytest.raises(ValueError, match="No dataset fault"):
        build_module._plant("camera-moved", clean, np.random.default_rng(0))


def test_an_expert_that_keeps_failing_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record_module, "record_episode", lambda *_: SimpleNamespace(success=False))
    with pytest.raises(BenchtopError, match="succeeded in only 0 of 14") as caught:
        record_module.record(2, 0)
    assert "benchtop envs expert-report pick_place" in caught.value.fix
