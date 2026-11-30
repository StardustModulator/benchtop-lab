# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`load_dataset` on datasets written by LeRobot itself: read-only, and the doctor sees what is there."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_data import DoctorDataset, diagnose, load_dataset
from benchtop_data.so101 import JOINT_NAMES
from benchtop_data.synthetic import synthetic_dataset

N_EPISODES = 6


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield


def _write(root: Path, dataset: DoctorDataset, *, fps: int = 30) -> Path:
    """Write a synthetic dataset with LeRobot's own writer (state and action only, no cameras)."""
    from lerobot.datasets import LeRobotDataset

    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
    }
    writer = LeRobotDataset.create(
        f"local/{root.name}",
        fps=fps,
        features=features,
        root=root,
        robot_type="so_follower",
        use_videos=False,
    )
    for episode in dataset.episodes:
        for state, action in zip(episode.values["observation.state"], episode.values["action"], strict=True):
            writer.add_frame(
                {
                    "observation.state": state.astype(np.float32),
                    "action": action.astype(np.float32),
                    "task": "pick up the cube",
                }
            )
        writer.save_episode()
    writer.finalize()
    return root


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory, offline: None) -> Path:
    return _write(tmp_path_factory.mktemp("doctor") / "clean", synthetic_dataset(N_EPISODES, seed=11))


def test_loads_episodes_and_columns(written: Path) -> None:
    source = synthetic_dataset(N_EPISODES, seed=11)
    loaded = load_dataset(written)
    assert loaded.path == str(written)
    assert loaded.repo_id is None
    assert (loaded.fps, loaded.robot_type, loaded.codebase_version[:3]) == (30.0, "so_follower", "v3.")
    assert [e.index for e in loaded.episodes] == list(range(N_EPISODES))
    assert [e.length for e in loaded.episodes] == [e.length for e in source.episodes]
    assert all(e.declared_length == e.length for e in loaded.episodes)
    first = loaded.episodes[2]
    assert first.frame_index is not None
    assert first.frame_index.tolist() == list(range(first.length))
    assert np.allclose(first.values["action"], source.episodes[2].values["action"], atol=1e-4)
    assert first.values["observation.state"].shape == (first.length, 6)
    assert "task_index" not in first.values  # bookkeeping columns are not features to check


def test_a_clean_lerobot_dataset_scores_100(written: Path) -> None:
    report = diagnose(written)
    assert report.score == 100, [f.title for f in report.findings]
    assert report.dataset.path == str(written)
    assert report.dataset.n_episodes == N_EPISODES
    assert [c.status for c in report.checks] == ["passed"] * 5


def test_the_dataset_is_not_modified(written: Path) -> None:
    before = {p: p.stat().st_mtime_ns for p in written.rglob("*") if p.is_file()}
    diagnose(written)
    assert {p: p.stat().st_mtime_ns for p in written.rglob("*") if p.is_file()} == before


def test_a_wrong_fps_written_by_lerobot_is_found(tmp_path: Path, offline: None) -> None:
    root = _write(tmp_path / "fast", synthetic_dataset(N_EPISODES, seed=11), fps=60)
    # LeRobot stamps frames at 1/60 s, so the data agree with the metadata; only the info remains
    report = diagnose(root, only=["D2"])
    assert [f.title for f in report.findings] == ["Recorded at 60 fps"]


def test_an_unreadable_path_is_explained(tmp_path: Path, offline: None) -> None:
    with pytest.raises(BenchtopError, match="not a LeRobot dataset"):
        diagnose(tmp_path)


def test_a_broken_lerobot_dataset_is_diagnosed(tmp_path: Path, offline: None) -> None:
    clean = synthetic_dataset(N_EPISODES, seed=11)
    radians = tuple(
        replace(
            e,
            values={k: np.concatenate([np.radians(v[:, :5]), v[:, 5:]], axis=1) for k, v in e.values.items()},
        )
        for e in clean.episodes
    )
    report = diagnose(_write(tmp_path / "radians", replace(clean, episodes=radians)))
    assert [f.title for f in report.findings_for("D5")] == [
        "observation.state: arm joints look like radians, not degrees",
        "action: arm joints look like radians, not degrees",
    ]
    assert report.score == 50
