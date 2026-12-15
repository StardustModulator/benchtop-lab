# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D17 · Calibration fingerprint: a recalibration partway through, or against a reference, is caught."""

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_data import (
    CalibrationFingerprint,
    DoctorConfig,
    DoctorDataset,
    Finding,
    JointRest,
    Severity,
    diagnose,
    fingerprint,
    load_fingerprint,
    run_checks,
)
from benchtop_data.checks.calibration import (
    CalibrationCheck,
    RestPoses,
    largest_shift,
    rest_poses,
    steady_drift,
)
from benchtop_data.dataset import ACTION, STATE
from benchtop_data.synthetic import replace_episode, synthetic_dataset

FOLDED = np.array([0.0, -98.0, 97.0, 72.0, 0.0])
"""The SO-101's folded pose, against its end stops: where many operators rest the arm between episodes."""


def _resting(n_episodes: int, *, seed: int = 0, spread: float = 0.3) -> DoctorDataset:
    """Episodes that all start from the folded pose (± `spread` degrees), as a teleoperated dataset does."""
    dataset = synthetic_dataset(n_episodes, seed=seed)
    rng = np.random.default_rng([seed, 99])
    for position, episode in enumerate(dataset.episodes):
        state, action = episode.values[STATE].copy(), episode.values[ACTION].copy()
        move = FOLDED + rng.normal(0.0, spread, 5) - action[0, :5]
        state[:, :5] += move
        action[:, :5] += move
        dataset = replace_episode(dataset, position, **{STATE: state, ACTION: action})
    return dataset


def _recalibrated(dataset: DoctorDataset, positions: range | list[int], shift: list[float]) -> DoctorDataset:
    """The leader arm recalibrated: every reading of these episodes moves by `shift` (° per arm joint)."""
    offset = np.array([*shift, 0.0])
    for position in positions:
        episode = dataset.episodes[position]
        moved = {name: episode.values[name] + offset for name in (STATE, ACTION)}
        dataset = replace_episode(dataset, position, **moved)
    return dataset


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, only=["D17"], config=config).findings)


@pytest.fixture(scope="module")
def resting() -> DoctorDataset:
    return _resting(20)


def test_one_calibration_passes(resting: DoctorDataset) -> None:
    report = run_checks(resting, only=["D17"])
    assert report.checks[0].status == "passed"
    assert not report.findings


def test_the_default_synthetic_dataset_passes() -> None:
    assert not _findings(synthetic_dataset(30, seed=4))  # starts vary by ±3°, with no step among them


def test_a_recalibration_partway_through_is_found(resting: DoctorDataset) -> None:
    shifted = _recalibrated(resting, range(12, 20), [0.0, 4.0, -3.0, 0.0, 0.0])
    (finding,) = _findings(shifted)
    assert finding.severity is Severity.WARNING
    assert finding.title == "Some episodes start from a shifted rest pose"
    assert finding.episodes == tuple(range(12, 20))
    assert re.search(
        r"shoulder_lift\.pos by \+(3\.[89]|4\.[01])°, elbow_flex\.pos by −(2\.[89]|3\.[01])°", finding.detail
    )
    assert "starts at episode 12 and persists" in finding.detail
    assert "where the other 12 episodes rest" in finding.detail
    assert "only the follower" in finding.detail
    assert "delete_episodes" in finding.fix
    assert "lerobot/calibration" in finding.fix
    assert finding.docs_url.endswith("#d17")


def test_the_smaller_side_is_named_with_shifts_relative_to_the_rest(resting: DoctorDataset) -> None:
    shifted = _recalibrated(resting, range(5), [3.0, 0.0, 0.0, 0.0, 0.0])
    (finding,) = _findings(shifted)
    assert finding.episodes == (0, 1, 2, 3, 4)
    assert re.search(r"shoulder_pan\.pos by \+(2\.[89]|3\.[01])°", finding.detail)  # 3° more than the rest
    assert "starts at episode 5" in finding.detail


def test_a_shift_within_the_tolerance_passes(resting: DoctorDataset) -> None:
    assert not _findings(_recalibrated(resting, range(10, 20), [1.5, 0.0, 0.0, 0.0, 0.0]))


def test_the_tolerance_is_configurable(resting: DoctorDataset) -> None:
    shifted = _recalibrated(resting, range(10, 20), [1.5, 0.0, 0.0, 0.0, 0.0])
    strict = DoctorConfig.model_validate({"calibration": {"max_shift_deg": 1.0}})
    assert [f.episodes for f in _findings(shifted, strict)] == [tuple(range(10, 20))]


def test_one_odd_start_is_not_a_recalibration(resting: DoctorDataset) -> None:
    assert not _findings(_recalibrated(resting, [7], [10.0, -8.0, 0.0, 0.0, 0.0]))


def test_a_shift_hidden_in_widely_varying_starts_is_not_claimed() -> None:
    loose = _resting(20, spread=5.0)
    assert not _findings(_recalibrated(loose, range(10, 20), [0.0, 3.0, 0.0, 0.0, 0.0]))


def test_episodes_are_taken_in_recording_order(resting: DoctorDataset) -> None:
    shifted = _recalibrated(resting, range(12, 20), [0.0, 4.0, 0.0, 0.0, 0.0])
    reversed_order = replace(shifted, episodes=tuple(reversed(shifted.episodes)))
    assert [f.episodes for f in _findings(reversed_order)] == [tuple(range(12, 20))]


def test_the_rest_pose_ignores_the_motion_that_follows(resting: DoctorDataset) -> None:
    rest = rest_poses(resting)
    assert rest is not None
    assert rest.feature == STATE
    assert rest.names == (
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
    )
    np.testing.assert_allclose(np.median(rest.poses, axis=0), FOLDED, atol=0.5)


def test_largest_shift_needs_enough_episodes_on_each_side(resting: DoctorDataset) -> None:
    rest = rest_poses(resting)
    assert rest is not None
    assert largest_shift(rest, DoctorConfig().calibration) is None  # nothing moves by more than 2°
    shifted = rest_poses(_recalibrated(resting, range(18, 20), [0.0, 9.0, 0.0, 0.0, 0.0]))
    assert shifted is not None
    assert largest_shift(shifted, DoctorConfig().calibration) is None  # 2 episodes < 5 per side


def test_other_robots_use_relative_limits(resting: DoctorDataset) -> None:
    other = replace(resting, robot_type="koch_follower")
    assert not _findings(other)
    shifted = _recalibrated(other, range(10, 20), [0.0, 0.0, 0.0, 6.0, 0.0])
    (finding,) = _findings(shifted)
    assert "wrist_flex.pos by +6" in finding.detail
    assert "°" not in finding.detail  # units unknown


def test_the_action_is_used_without_a_state(resting: DoctorDataset) -> None:
    shifted = _recalibrated(resting, range(12, 20), [0.0, 4.0, 0.0, 0.0, 0.0])
    features = {k: v for k, v in shifted.features.items() if k != STATE}
    episodes = tuple(
        replace(e, values={k: v for k, v in e.values.items() if k != STATE}) for e in shifted.episodes
    )
    commanded = replace(shifted, features=features, episodes=episodes)
    rest = rest_poses(commanded)
    assert rest is not None
    assert rest.feature == ACTION
    assert [f.episodes for f in _findings(commanded)] == [tuple(range(12, 20))]


def test_skip_reasons(resting: DoctorDataset) -> None:
    def reason(dataset: DoctorDataset) -> str | None:
        return run_checks(dataset, only=["D17"]).checks[0].skipped_reason

    assert reason(resting) is None
    assert reason(replace(resting, episodes=())) == "the dataset has no episodes (see D1)"
    few = replace(resting, episodes=resting.episodes[:5])
    assert reason(few) == (
        "comparing calibrations needs at least 10 episodes or a reference fingerprint "
        "(calibration_reference=...)"
    )
    assert reason(replace(few, calibration_reference=fingerprint(resting))) is None
    bare = replace(resting, features={}, episodes=tuple(replace(e, values={}) for e in resting.episodes))
    assert reason(bare) == f"the dataset has neither a usable {STATE} nor {ACTION} (see D1)"


# The reference fingerprint


def test_a_fingerprint_summarises_the_rest_pose(resting: DoctorDataset) -> None:
    signature = fingerprint(resting)
    assert signature.source == resting.source
    assert signature.robot_type == "so_follower"
    assert [joint.name for joint in signature.joints][:2] == ["shoulder_pan.pos", "shoulder_lift.pos"]
    lift = signature.joint("shoulder_lift.pos")
    assert lift is not None
    assert lift.rest == pytest.approx(-98.0, abs=0.5)
    assert 0.0 < lift.spread < 1.0
    assert lift.episodes == 20
    assert signature.joint("gripper.pos") is None


def test_the_same_arm_matches_its_reference(resting: DoctorDataset) -> None:
    later = _resting(8, seed=5)
    assert not _findings(replace(later, calibration_reference=fingerprint(resting)))


def test_a_recalibrated_arm_differs_from_its_reference(resting: DoctorDataset) -> None:
    later = _recalibrated(_resting(8, seed=5), range(8), [0.0, 0.0, 5.0, 0.0, 0.0])
    (finding,) = _findings(replace(later, calibration_reference=fingerprint(resting)))
    assert finding.severity is Severity.WARNING
    assert finding.title == "The rest pose differs from the reference arm's"
    assert re.search(r"elbow_flex\.pos by \+(4\.[89]|5\.[01])°", finding.detail)
    assert "the tolerance is 2°" in finding.detail
    assert finding.episodes == tuple(range(8))


def test_a_reference_of_another_robot_has_nothing_in_common(resting: DoctorDataset) -> None:
    other = CalibrationFingerprint(
        source="koch", joints=(JointRest(name="waist", rest=0.0, spread=0.1, episodes=4),)
    )
    (finding,) = _findings(replace(resting, calibration_reference=other))
    assert finding.severity is Severity.INFO
    assert "no joints in common" in finding.title
    assert "waist" in finding.detail


def test_fingerprint_files_round_trip_through_diagnose(resting: DoctorDataset, tmp_path: Path) -> None:
    path = tmp_path / "arm.json"
    path.write_text(fingerprint(resting).model_dump_json(), encoding="utf-8")
    assert load_fingerprint(path) == fingerprint(resting)
    later = _recalibrated(_resting(8, seed=5), range(8), [0.0, 0.0, 5.0, 0.0, 0.0])
    report = diagnose(later, calibration_reference=path)
    assert [f.title for f in report.findings if f.check_id == "D17"] == [
        "The rest pose differs from the reference arm's"
    ]


def test_fingerprinting_needs_an_arm() -> None:
    bare = synthetic_dataset(2)
    bare = replace(bare, features={}, episodes=tuple(replace(e, values={}) for e in bare.episodes))
    with pytest.raises(BenchtopError, match="Cannot fingerprint the calibration"):
        fingerprint(bare)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{", "is not valid JSON"),
        (json.dumps({"schema_version": 1, "joints": []}), "joints"),
        (
            json.dumps(
                {
                    "schema_version": 1,
                    "joints": [
                        {"name": "a", "rest": 0.0, "spread": 0.0, "episodes": 1},
                        {"name": "a", "rest": 1.0, "spread": 0.0, "episodes": 1},
                    ],
                }
            ),
            "appear more than once",
        ),
    ],
)
def test_bad_fingerprint_files_are_explained(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "arm.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(BenchtopError, match=message):
        load_fingerprint(path)


def test_a_missing_fingerprint_file_is_explained(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="Cannot read the calibration fingerprint"):
        load_fingerprint(tmp_path / "missing.json")


def _drifted(dataset: DoctorDataset, total: list[float]) -> DoctorDataset:
    """Every reading moves a little more each episode, `total` degrees (per arm joint) over the recording."""
    count = len(dataset.episodes)
    for position in range(count):
        dataset = _recalibrated(dataset, [position], [t * position / (count - 1) for t in total])
    return dataset


def test_a_slow_drift_is_a_note_not_a_recalibration(resting: DoctorDataset) -> None:
    """A rest pose that creeps 6° over 20 episodes passes every step test; a line fits it better."""
    drifting = _drifted(resting, [0.0, 6.0, 0.0, 0.0, 0.0])
    settings = DoctorConfig().calibration
    shift = largest_shift(_rest(drifting), settings)
    assert shift is not None
    assert shift.moved[1]  # a step test alone would call it a recalibration halfway
    assert shift.drifting[1]
    drift = steady_drift(_rest(drifting), settings)
    assert drift is not None
    assert drift.drifting.tolist() == [False, True, False, False, False]
    assert drift.trend[1] == pytest.approx(6.0, abs=0.4)
    report = run_checks(drifting, only=["D17"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "The rest pose drifts across the recording"
    assert re.search(r"shoulder_lift\.pos by \+(5\.[6-9]|6\.[0-4])°", finding.detail)
    assert "From episode 0 to episode 19" in finding.detail
    assert "horn" in finding.fix
    assert report.score == 100


def test_a_step_on_top_of_a_drift_is_still_a_recalibration(resting: DoctorDataset) -> None:
    """One joint creeps, another jumps at episode 12: the jump is the finding, and only its joint is named."""
    both = _recalibrated(
        _drifted(resting, [6.0, 0.0, 0.0, 0.0, 0.0]), range(12, 20), [0.0, 0.0, -4.0, 0.0, 0.0]
    )
    (finding,) = _findings(both)
    assert finding.severity is Severity.WARNING
    assert finding.title == "Some episodes start from a shifted rest pose"
    assert "elbow_flex.pos by −" in finding.detail
    assert "shoulder_pan" not in finding.detail


def _rest(dataset: DoctorDataset) -> RestPoses:
    measured = rest_poses(dataset)
    assert measured is not None
    return measured


def test_a_recalibration_is_never_mistaken_for_a_drift(resting: DoctorDataset) -> None:
    shifted = _recalibrated(resting, range(12, 20), [0.0, 4.0, -3.0, 0.0, 0.0])
    assert steady_drift(_rest(shifted), DoctorConfig().calibration) is None


def test_a_steady_pose_does_not_drift(resting: DoctorDataset) -> None:
    assert steady_drift(_rest(resting), DoctorConfig().calibration) is None
    assert steady_drift(_rest(_resting(8)), DoctorConfig().calibration) is None  # too few episodes


@pytest.mark.parametrize(("episodes", "recorded"), [(10, 8), (20, 1)])
def test_null_false_positive_rate_backs_adr_026(episodes: int, recorded: int) -> None:
    """ADR-026: with starts varying ±3° and no recalibration, D17 claims a shift or a drift in 8 of 2000
    datasets of 10 episodes (0.4%) and 1 of 2000 of 20 (0.05%). Seeded: 2000 simulated datasets of five arm
    joints each, judged by the check's own rule (`CalibrationCheck._within`): the ADR's figures exactly."""
    settings = DoctorConfig().calibration
    check = CalibrationCheck()
    rng = np.random.default_rng(2026)
    names = tuple(f"joint {k}" for k in range(5))
    carrier = synthetic_dataset(1, seed=0)  # `_within` reads its id and path only, for the delete command
    claims = 0
    for _ in range(2000):
        poses = rng.uniform(-3.0, 3.0, (episodes, 5))
        rest = RestPoses(STATE, names, tuple(range(episodes)), poses, np.full(5, settings.max_shift_deg), "°")
        claims += bool(check._within(carrier, rest, settings))
    assert claims == recorded


def test_signed_values_are_rounded_before_they_are_signed() -> None:
    check = CalibrationCheck()
    assert check._signed(4.06, "°") == "+4.1°"
    assert check._signed(-3.0, "°") == "\N{MINUS SIGN}3°"
    assert check._signed(0.04, "°") == "0°"
    assert check._signed(-0.04, "") == "0"


def test_a_reference_of_another_robot_type_is_not_compared(resting: DoctorDataset) -> None:
    reference = fingerprint(resting).model_copy(update={"robot_type": "so100_follower"})
    shifted = _recalibrated(resting, range(20), [0.0, 5.0, 0.0, 0.0, 0.0])
    (finding,) = _findings(replace(shifted, calibration_reference=reference))
    assert finding.severity is Severity.INFO
    assert finding.title == "The reference fingerprint is from another robot"
    assert "so100_follower" in finding.detail


@pytest.mark.parametrize("older", ["so101_follower", "SO101", " so_follower "])
def test_a_reference_under_another_so101_name_is_compared(resting: DoctorDataset, older: str) -> None:
    # Regression: raw string comparison called `so101_follower` (older LeRobot) "another robot" than
    # `so_follower` (LeRobot 0.7), so a real recalibration of the same arm went unreported.
    reference = fingerprint(resting).model_copy(update={"robot_type": older})
    shifted = _recalibrated(resting, range(20), [0.0, 5.0, 0.0, 0.0, 0.0])
    titles = [finding.title for finding in _findings(replace(shifted, calibration_reference=reference))]
    assert titles
    assert "The reference fingerprint is from another robot" not in titles


def test_a_missing_reading_does_not_lose_the_episode(resting: DoctorDataset) -> None:
    state = resting.episodes[3].values[STATE].copy()
    state[0, 1] = np.nan
    glitched = rest_poses(replace_episode(resting, 3, **{STATE: state}))
    clean = rest_poses(resting)
    assert glitched is not None
    assert clean is not None
    assert np.allclose(glitched.poses[3], clean.poses[3], atol=0.5)
