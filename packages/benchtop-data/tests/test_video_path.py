# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The real video path: LeRobot encodes the camera, `diagnose(..., video=True)` decodes and measures it.

The other D13–D15 tests measure synthetic frames directly; these check that the same findings survive
LeRobot's lossy video codec and the batched decoding in `benchtop_core.compat`.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_data import diagnose, load_dataset
from benchtop_data.checks._video import NOT_READ
from benchtop_data.dataset import STATE
from benchtop_data.so101 import JOINT_NAMES
from benchtop_data.synthetic import synthetic_dataset
from benchtop_data.synthetic_video import FRONT, film_episode, frozen, with_sweep
from benchtop_data.vision import measure_frames

pytestmark = pytest.mark.slow

type Frames = Sequence[npt.NDArray[np.uint8]]
VISION = ("D13", "D14", "D15")
N_EPISODES = 3


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield


def _write(
    root: Path, films: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], Frames]]
) -> Path:
    """Write episodes of (state, action, front frames) with LeRobot's own writer and video encoder."""
    from lerobot.datasets import LeRobotDataset

    height, width = films[0][2][0].shape[:2]
    features: dict[str, dict[str, object]] = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        FRONT: {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]},
    }
    writer = LeRobotDataset.create(
        f"local/{root.name}", fps=30, features=features, root=root, robot_type="so_follower"
    )
    for state, action, frames in films:
        for row, frame in enumerate(frames):
            writer.add_frame(
                {
                    "observation.state": state[row].astype(np.float32),
                    "action": action[row].astype(np.float32),
                    FRONT: frame,
                    "task": "pick up the cube",
                }
            )
        writer.save_episode()
    writer.finalize()
    return root


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory, offline: None) -> tuple[Path, Path, list[Frames]]:
    """A clean three-episode recording of a sweeping arm, and the same with a stall in episode 1."""
    dataset = with_sweep(synthetic_dataset(N_EPISODES, seed=21))
    frames: list[Frames] = [film_episode(dataset, position, seed=5) for position in range(N_EPISODES)]
    films = [(e.values[STATE], e.values["action"], f) for e, f in zip(dataset.episodes, frames, strict=True)]
    root = tmp_path_factory.mktemp("video")
    clean = _write(root / "clean", films)
    stalled_films = list(films)
    stalled_films[1] = (films[1][0], films[1][1], frozen(frames[1], 40, 47))
    stalled = _write(root / "stalled", stalled_films)
    return clean, stalled, frames


def test_load_dataset_measures_every_frame_of_every_episode(
    recorded: tuple[Path, Path, list[Frames]],
) -> None:
    clean, _, frames = recorded
    dataset = load_dataset(clean, video=True)
    assert dataset.has_video
    assert dataset.camera_names == (FRONT,)
    for episode, original in zip(dataset.episodes, frames, strict=True):
        track = episode.cameras[FRONT]
        assert track.n_frames == episode.length == len(original)
        assert (track.height, track.width) == original[0].shape[:2]
        expected = measure_frames(original)
        # The codec is lossy: brightness stays within a level or two, the background plate within a few.
        assert np.max(np.abs(track.brightness - expected.brightness)) < 3.0
        assert float(np.mean(np.abs(track.plate.astype(float) - expected.plate.astype(float)))) < 4.0
    assert not load_dataset(clean).has_video


def test_a_clean_recording_passes_the_vision_checks(recorded: tuple[Path, Path, list[Frames]]) -> None:
    clean, _, _ = recorded
    report = diagnose(clean, video=True, only=list(VISION))
    assert {c.check_id: c.status for c in report.checks} == dict.fromkeys(VISION, "passed")
    assert not report.findings
    without = diagnose(clean, only=list(VISION))
    assert {c.skipped_reason for c in without.checks} == {NOT_READ}


def test_a_stall_survives_the_codec_and_is_found(recorded: tuple[Path, Path, list[Frames]]) -> None:
    _, stalled, _ = recorded
    report = diagnose(stalled, video=True, only=list(VISION))
    (finding,) = report.findings
    assert finding.check_id == "D15"
    assert finding.title == "The front camera stalls"
    assert finding.episodes == (1,)
