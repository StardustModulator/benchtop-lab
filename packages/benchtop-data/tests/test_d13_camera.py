# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D13 · Camera stability: a bumped camera is caught; sensor noise and arm motion are not mistaken for it."""

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_data import DoctorConfig, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks._video import NOT_READ
from benchtop_data.synthetic import synthetic_dataset
from benchtop_data.synthetic_video import (
    FRONT,
    CameraPose,
    Filmed,
    Scene,
    film_episode,
    reference_film,
    with_cameras,
)

WRIST = "observation.images.wrist"


@pytest.fixture
def filmed() -> Filmed:
    return reference_film()


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, only=["D13"], config=config).findings)


def _moved(filmed: Filmed, position: int, pose: CameraPose) -> DoctorDataset:
    return filmed.with_frames(position, film_episode(filmed.dataset, position, pose=pose, seed=5))


def test_a_steady_camera_passes(filmed: Filmed) -> None:
    report = run_checks(filmed.dataset, only=["D13"])
    assert report.checks[0].status == "passed"
    assert not report.findings


@pytest.mark.parametrize(
    "pose",
    [
        CameraPose(shift_x=0.04),
        CameraPose(shift_y=0.035),
        CameraPose(rotation_deg=2.5),
        CameraPose(zoom=1.06),
    ],
)
def test_a_bumped_camera_is_found(filmed: Filmed, pose: CameraPose) -> None:
    (finding,) = _findings(_moved(filmed, 4, pose))
    assert finding.severity is Severity.WARNING
    assert finding.title == "The front camera moved"
    assert finding.episodes == (4,)
    assert "episode 4" in finding.detail
    assert "delete_episodes" in finding.fix
    assert finding.docs_url.endswith("#d13")


def test_a_shift_within_the_tolerance_passes(filmed: Filmed) -> None:
    assert not _findings(_moved(filmed, 4, CameraPose(shift_x=0.01, rotation_deg=0.3)))


def test_the_tolerance_is_configurable(filmed: Filmed) -> None:
    moved = _moved(filmed, 4, CameraPose(shift_x=0.01))
    strict = DoctorConfig.model_validate({"camera": {"max_shift": 0.005}})
    assert [f.episodes for f in _findings(moved, strict)] == [(4,)]


def test_the_first_episode_is_not_the_yardstick(filmed: Filmed) -> None:
    """When episode 0 is the odd one out, it is the one reported, not all the others."""
    (finding,) = _findings(_moved(filmed, 0, CameraPose(shift_x=-0.05)))
    assert finding.episodes == (0,)


def test_a_camera_moved_for_the_second_half_is_reported_once_per_episode() -> None:
    dataset = synthetic_dataset(6, seed=8)
    moved = with_cameras(dataset, poses={k: CameraPose(shift_x=0.04) for k in (3, 4, 5)}, seed=8)
    (finding,) = _findings(moved)
    assert finding.episodes == (3, 4, 5)  # an even split is judged against where the recording started
    assert "episodes 3, 4 and 5" in finding.detail


def test_an_unrecognisable_view_is_reported(filmed: Filmed) -> None:
    other = film_episode(filmed.dataset, 2, scene=Scene(seed=77), seed=5)
    (finding,) = _findings(filmed.with_frames(2, other))
    assert finding.title == "The front camera's view changed beyond recognition"
    assert finding.episodes == (2,)


def test_a_featureless_scene_is_an_info_not_a_warning() -> None:
    filmed = with_cameras(synthetic_dataset(4, seed=3))
    episodes = tuple(  # a scene without texture: every plate a flat grey picture
        replace(
            e, cameras={FRONT: replace(e.cameras[FRONT], plate=np.full_like(e.cameras[FRONT].plate, 128))}
        )
        for e in filmed.episodes
    )
    blank = replace(filmed, episodes=episodes)
    (finding,) = _findings(blank)
    assert finding.severity is Severity.INFO
    assert "Could not measure" in finding.title
    assert run_checks(blank, only=["D13"]).score == 100


def test_arm_mounted_cameras_are_left_out() -> None:
    dataset = synthetic_dataset(3, seed=1)
    wrist = with_cameras(dataset, cameras=(WRIST,), poses={1: CameraPose(shift_x=0.2)})
    outcome = run_checks(wrist, only=["D13"]).checks[0]
    assert outcome.status == "skipped"
    assert outcome.skipped_reason is not None
    assert "rides on the arm" in outcome.skipped_reason
    named = DoctorConfig.model_validate({"camera": {"arm_mounted": ["gripper"]}})
    assert [f.title for f in _findings(wrist, named)] == ["The wrist camera moved"]


def test_skip_reasons(filmed: Filmed) -> None:
    def reason(dataset: DoctorDataset) -> str | None:
        return run_checks(dataset, only=["D13"]).checks[0].skipped_reason

    assert reason(synthetic_dataset(3)) == "the dataset has no cameras"
    unread = replace(filmed.dataset, episodes=tuple(replace(e, cameras={}) for e in filmed.dataset.episodes))
    assert reason(unread) == NOT_READ
    one = with_cameras(synthetic_dataset(1, seed=2))
    assert reason(one) == "comparing camera poses needs at least 2 episodes with frames"


def _table_with_a_mat(noise_seed: int, mat_shift: int = 0) -> npt.NDArray[np.uint8]:
    """A plain table with a dozen small marks spread over it and one large textured mat (a 120 × 160 plate).

    The mat holds most of the features, so when only the mat moves, the features that agree sit on it alone.
    """
    rng = np.random.default_rng(7)
    xs = np.mgrid[0:120, 0:160][1]
    image = 100.0 + 0.25 * xs
    for k in range(12):
        row, col = 8 + (k // 4) * 40 + int(rng.integers(0, 20)), 8 + (k % 4) * 38 + int(rng.integers(0, 15))
        if 30 <= row <= 65 and 40 <= col <= 125:  # keep the marks off the mat
            row = 100
        image[row : row + 7, col : col + 7] = rng.uniform(20, 230)
    image[35:60, 45 + mat_shift : 115 + mat_shift] = np.kron(rng.uniform(20, 230, (5, 14)), np.ones((5, 5)))
    noisy = image + np.random.default_rng(noise_seed).normal(0.0, 2.0, image.shape)
    return np.asarray(np.clip(np.rint(noisy), 0, 255), np.uint8)


def _plates(filmed: Filmed, mat_shifts: dict[int, int]) -> DoctorDataset:
    """The filmed dataset with every front plate replaced by the mat table (the mat shifted where asked)."""
    episodes = []
    for position, episode in enumerate(filmed.dataset.episodes):
        plate = _table_with_a_mat(position, mat_shifts.get(position, 0))
        episodes.append(replace(episode, cameras={FRONT: replace(episode.cameras[FRONT], plate=plate)}))
    return replace(filmed.dataset, episodes=tuple(episodes))


def test_one_moved_object_is_not_a_moved_camera(filmed: Filmed) -> None:
    """Only the mat moved in episode 3: the camera did not, so D13 notes it and does not warn."""
    dataset = _plates(filmed, {3: 8})
    report = run_checks(dataset, only=["D13"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "Part of the front camera's view changed"
    assert finding.episodes == (3,)
    assert "cover less than 25% of the front picture" in finding.detail
    assert report.score == 100
    assert not _findings(_plates(filmed, {}))


def test_without_the_spread_rule_the_moved_object_reads_as_a_moved_camera(filmed: Filmed) -> None:
    """The adversarial control: the same plates, judged on any agreeing features, blame the camera."""
    loose = DoctorConfig.model_validate({"camera": {"min_spread": 0.01}})
    (finding,) = _findings(_plates(filmed, {3: 8}), loose)
    assert finding.title == "The front camera moved"
    assert finding.episodes == (3,)


def test_an_unrecognisable_first_episode_falls_back_to_the_next_reference(filmed: Filmed) -> None:
    """Episode 0 matches nothing: the others are measured against episode 1 and episode 0 is reported."""
    other = film_episode(filmed.dataset, 0, scene=Scene(seed=77), seed=5)
    (finding,) = _findings(filmed.with_frames(0, other))
    assert finding.severity is Severity.WARNING
    assert finding.title == "The front camera's view changed beyond recognition"
    assert finding.episodes == (0,)
