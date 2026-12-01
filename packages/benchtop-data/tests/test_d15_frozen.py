# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D15 · Frozen frames: a stalled or slow camera is caught; a still picture of a still arm is not."""

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_data import DoctorConfig, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks.frozen import copy_runs
from benchtop_data.dataset import STATE
from benchtop_data.synthetic import replace_episode, synthetic_dataset
from benchtop_data.synthetic_video import (
    FRONT,
    Filmed,
    attach_frames,
    film_dataset,
    film_episode,
    film_wrist,
    frozen,
    with_sweep,
)

WRIST = "observation.images.wrist"


@pytest.fixture(scope="module")
def sweeping() -> Filmed:
    """Six episodes in which the arm also pans ±25° every 2 s, so it moves clearly in most frames.

    The plain synthetic pick moves at about 0.3°/frame, below D15's 1°/frame "moving" line; a teleoperated arm
    sweeping across the table is the case D15 is about.
    """
    return film_dataset(with_sweep(synthetic_dataset(6, seed=21)), seed=5)


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, only=["D15"], config=config).findings)


def _half_rate(frames: list[npt.NDArray[np.uint8]]) -> list[npt.NDArray[np.uint8]]:
    """A 15 fps camera in a 30 fps recording: every other frame is a copy of the one before."""
    return [frames[k - 1] if k % 2 else frames[k] for k in range(len(frames))]


def test_a_live_camera_passes(sweeping: Filmed) -> None:
    report = run_checks(sweeping.dataset, only=["D15"])
    assert report.checks[0].status == "passed"
    assert not report.findings


def test_a_stall_while_the_arm_moves_is_found(sweeping: Filmed) -> None:
    stalled = sweeping.with_frames(3, frozen(sweeping.frames[3], 40, 46))
    (finding,) = _findings(stalled)
    assert finding.severity is Severity.WARNING
    assert finding.title == "The front camera stalls"
    assert finding.episodes == (3,)
    assert "episode 3, 5 frames = 0.17\u00a0s from frame 41" in finding.detail
    assert "USB" in finding.fix
    assert finding.docs_url.endswith("#d15")


def test_the_longest_stall_is_the_one_described(sweeping: Filmed) -> None:
    dataset = sweeping.with_frames(1, frozen(sweeping.frames[1], 20, 24))
    dataset = replace(sweeping, dataset=dataset).with_frames(4, frozen(sweeping.frames[4], 30, 40))
    (finding,) = _findings(dataset)
    assert finding.episodes == (1, 4)
    assert "episodes 1 and 4" in finding.detail
    assert "the longest: episode 4, 9 frames" in finding.detail


def test_two_repeated_frames_are_not_a_stall(sweeping: Filmed) -> None:
    assert not _findings(sweeping.with_frames(3, frozen(sweeping.frames[3], 40, 43)))


def test_the_stall_length_is_configurable(sweeping: Filmed) -> None:
    dataset = sweeping.with_frames(3, frozen(sweeping.frames[3], 40, 43))
    strict = DoctorConfig.model_validate({"frozen": {"min_run_frames": 2}})
    assert [f.title for f in _findings(dataset, strict)] == ["The front camera stalls"]


def test_a_still_picture_of_a_still_arm_is_not_a_stall(sweeping: Filmed) -> None:
    episode = sweeping.dataset.episodes[2]
    state = episode.values[STATE].copy()
    state[40:70] = state[40]  # the operator pauses for a second
    paused = replace_episode(sweeping.dataset, 2, **{STATE: state})
    frames = frozen(film_episode(paused, 2, seed=5), 40, 70)  # and the picture, rightly, stands still
    assert not _findings(attach_frames(paused, 2, FRONT, frames))


def test_a_camera_slower_than_the_dataset_repeats_frames(sweeping: Filmed) -> None:
    (finding,) = _findings(sweeping.with_frames(2, _half_rate(sweeping.frames[2])))
    assert finding.severity is Severity.WARNING
    assert finding.title == "The front camera repeats frames"
    assert finding.episodes == (2,)
    assert "median 50%" in finding.detail
    assert "about 15 new frames per second, not 30" in finding.detail
    assert "at least 30\u00a0fps" in finding.fix


def test_a_stalled_episode_is_not_also_reported_as_repeating(sweeping: Filmed) -> None:
    frames = frozen(_half_rate(sweeping.frames[2]), 40, 60)
    (finding,) = _findings(sweeping.with_frames(2, frames))
    assert finding.title == "The front camera stalls"


def test_a_camera_that_never_sees_the_arm_is_left_out(sweeping: Filmed) -> None:
    dataset = sweeping.dataset
    for position, frames in enumerate(sweeping.frames):
        dataset = replace(sweeping, dataset=dataset).with_frames(position, frozen(frames, 0, len(frames)))
    report = run_checks(dataset, only=["D15"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "The front camera does not seem to see the arm"
    assert "changes in only 0% of the frames" in finding.detail
    assert report.score == 100


def test_too_little_motion_to_judge_is_a_skip_reason() -> None:
    """The plain synthetic pick barely reaches 1°/frame: D15 says it could not judge, it does not pass."""
    slow = film_dataset(synthetic_dataset(2, seed=4), seed=1)
    stalled = slow.with_frames(0, frozen(slow.frames[0], 0, len(slow.frames[0])))
    result = run_checks(stalled, only=["D15"]).checks[0]
    assert result.status == "skipped"
    assert result.skipped_reason is not None
    assert result.skipped_reason.startswith("the arm moves in only ")
    assert "DoctorConfig.frozen.min_moving_frames" in result.skipped_reason
    lowered = DoctorConfig.model_validate({"frozen": {"min_moving_frames": 1}})
    assert run_checks(stalled, only=["D15"], config=lowered).checks[0].status != "skipped"


def _moving_frames(dataset: DoctorDataset, position: int) -> int:
    """Frames in which the pan moved at least 1° (the only joint the sweep drives clearly)."""
    state = dataset.episodes[position].values[STATE]
    return int(np.sum(np.abs(np.diff(state[:, :3], axis=0)).max(axis=1) >= 1.0))


def test_a_camera_filmed_in_too_few_moving_frames_gets_a_note(sweeping: Filmed) -> None:
    """The dataset moves enough, but a second camera recorded only one episode: too little to judge it."""
    dataset = sweeping.dataset
    one = _moving_frames(dataset, 0)
    config = DoctorConfig.model_validate({"frozen": {"min_moving_frames": one + 1}})
    side = attach_frames(dataset, 0, "observation.images.side", film_episode(dataset, 0, seed=9))
    report = run_checks(side, only=["D15"], config=config)
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "Too little arm motion to judge the side camera"
    assert f"moves in only {one} frames" in finding.detail
    assert report.score == 100


@pytest.fixture(scope="module")
def wrist(sweeping: Filmed) -> Filmed:
    """The sweeping dataset filmed by a camera riding on the arm, looking down at the hand."""
    frames = tuple(film_wrist(sweeping.dataset, position, seed=3) for position in range(6))
    dataset = sweeping.dataset
    for position, episode_frames in enumerate(frames):
        dataset = attach_frames(dataset, position, WRIST, episode_frames)
    return Filmed(dataset=dataset, frames=frames, camera=WRIST)


def test_a_live_wrist_camera_passes(wrist: Filmed) -> None:
    assert not _findings(wrist.dataset)


def test_a_wrist_camera_stall_is_a_note_not_a_warning(wrist: Filmed) -> None:
    """A close, plain surface can look still from the hand, so a still wrist picture is only reported."""
    (finding,) = _findings(wrist.with_frames(3, frozen(wrist.frames[3], 40, 46)))
    assert finding.severity is Severity.INFO
    assert finding.title == "The wrist camera stalls"
    assert finding.episodes == (3,)
    assert "rides on the arm" in finding.detail
    static = DoctorConfig.model_validate({"camera": {"arm_mounted": []}})
    (warning,) = _findings(wrist.with_frames(3, frozen(wrist.frames[3], 40, 46)), static)
    assert warning.severity is Severity.WARNING
    assert "rides on the arm" not in warning.detail


def test_a_half_rate_wrist_camera_is_a_note(wrist: Filmed) -> None:
    dataset = wrist.dataset
    for position in range(len(wrist.frames)):
        dataset = replace(wrist, dataset=dataset).with_frames(position, _half_rate(wrist.frames[position]))
    (finding,) = _findings(dataset)
    assert finding.severity is Severity.INFO
    assert finding.title == "The wrist camera repeats frames"


def test_other_robots_use_relative_limits(sweeping: Filmed) -> None:
    other = replace(sweeping, dataset=replace(sweeping.dataset, robot_type="koch_follower"))
    assert not _findings(other.dataset)
    (finding,) = _findings(other.with_frames(3, frozen(sweeping.frames[3], 40, 46)))
    assert finding.title == "The front camera stalls"


def test_skip_reasons(sweeping: Filmed) -> None:
    def reason(dataset: DoctorDataset) -> str | None:
        return run_checks(dataset, only=["D15"]).checks[0].skipped_reason

    assert reason(synthetic_dataset(2)) == "the dataset has no cameras"
    features = {k: v for k, v in sweeping.dataset.features.items() if k != STATE}
    episodes = tuple(
        replace(e, values={k: v for k, v in e.values.items() if k != STATE})
        for e in sweeping.dataset.episodes
    )
    stateless = replace(sweeping.dataset, features=features, episodes=episodes)
    assert reason(stateless) == f"telling a frozen camera from a still arm needs {STATE} (see D1)"


def test_copy_runs() -> None:
    copies = np.array([False, True, True, False, True, False, False, True])
    assert copy_runs(copies) == [(1, 3), (4, 5), (7, 8)]
    assert copy_runs(np.zeros(4, bool)) == []


def test_frames_that_do_not_match_the_joint_rows_are_noted(sweeping: Filmed) -> None:
    short = sweeping.with_frames(2, sweeping.frames[2][:-5])
    report = run_checks(short, only=["D15"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "The front frames and the joint rows disagree"
    assert finding.episodes == (2,)
    assert report.score == 100


def test_a_zero_frame_rate_is_a_skip_reason_not_a_crash(sweeping: Filmed) -> None:
    """Regression (S34 cross-review): a stall's length in seconds divided by fps = 0."""
    stalled = sweeping.with_frames(3, frozen(sweeping.frames[3], 40, 46))
    report = run_checks(replace(stalled, fps=0.0), only=["D13", "D14", "D15", "D16", "D17"])
    (d15,) = [check for check in report.checks if check.check_id == "D15"]
    assert d15.skipped_reason == "the metadata frame rate is not a positive number (see D2)"
