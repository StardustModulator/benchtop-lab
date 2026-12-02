# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`load_dataset` on datasets written by LeRobot itself: read-only, and the doctor sees what is there."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_data import REGISTRY, DoctorDataset, diagnose, load_dataset
from benchtop_data.dataset import measure_video
from benchtop_data.so101 import JOINT_NAMES
from benchtop_data.synthetic import SUCCESS, replace_episode, synthetic_dataset

if TYPE_CHECKING:
    from benchtop_core.compat import DatasetView

N_EPISODES = 6


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield


def _write(root: Path, dataset: DoctorDataset, *, fps: int = 30) -> Path:
    """Write a synthetic dataset with LeRobot's own writer (state, action, any success column; no cameras)."""
    from lerobot.datasets import LeRobotDataset

    features: dict[str, dict[str, object]] = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
    }
    labelled = SUCCESS in dataset.features
    if labelled:
        features[SUCCESS] = {"dtype": "bool", "shape": (1,), "names": None}
    writer = LeRobotDataset.create(
        f"local/{root.name}",
        fps=fps,
        features=features,
        root=root,
        robot_type="so_follower",
        use_videos=False,
    )
    for episode in dataset.episodes:
        for row, (state, action) in enumerate(
            zip(episode.values["observation.state"], episode.values["action"], strict=True)
        ):
            frame: dict[str, object] = {
                "observation.state": state.astype(np.float32),
                "action": action.astype(np.float32),
                "task": "pick up the cube",
            }
            if labelled:
                frame[SUCCESS] = episode.values[SUCCESS][row].astype(bool)
            writer.add_frame(frame)
        writer.save_episode()
    writer.finalize()
    return root


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory, offline: None) -> Path:
    clean = synthetic_dataset(N_EPISODES, seed=11, success_labels=True)
    return _write(tmp_path_factory.mktemp("doctor") / "clean", clean)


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
    assert first.values[SUCCESS].ravel().tolist() == [0.0] * (first.length - 1) + [1.0]
    assert "task_index" not in first.values  # bookkeeping columns are not features to check


def test_a_clean_lerobot_dataset_scores_100(written: Path) -> None:
    report = diagnose(written)
    assert report.score == 100, [f.title for f in report.findings]
    assert report.dataset.path == str(written)
    assert report.dataset.n_episodes == N_EPISODES
    cameraless = {"D13", "D14", "D15"}
    skipped = {*cameraless, "D17"}  # D17 compares at least 10 episodes, or the dataset with a reference
    skipped.add("D11")  # no object positions: no environment state, no annotations
    assert [c.status for c in report.checks if c.check_id not in skipped] == ["passed"] * (
        len(REGISTRY) - len(skipped)
    )
    reasons = {c.check_id: c.skipped_reason for c in report.checks if c.check_id in skipped}
    assert reasons == dict.fromkeys(cameraless, "the dataset has no cameras") | {
        "D17": "comparing calibrations needs at least 10 episodes or a reference fingerprint "
        "(calibration_reference=...)",
        "D11": "no object start positions: record observation.environment_state in simulation, or add "
        "start_positions to an annotations file",
    }


def test_the_dataset_is_not_modified(written: Path) -> None:
    before = {p: p.stat().st_mtime_ns for p in written.rglob("*") if p.is_file()}
    diagnose(written)
    assert {p: p.stat().st_mtime_ns for p in written.rglob("*") if p.is_file()} == before


def test_lerobot_timestamps_follow_its_fps_so_only_the_info_remains(tmp_path: Path, offline: None) -> None:
    root = _write(tmp_path / "fast", synthetic_dataset(N_EPISODES, seed=11), fps=60)
    # LeRobot stamps frames at 1/60 s, so the data agree with the metadata; only the info remains
    report = diagnose(root, only=["D2"])
    assert [f.title for f in report.findings] == ["Recorded at 60\u00a0fps"]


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


class _FakeView:
    """Enough of `DatasetView` for `from_view`: rows out of order, one episode missing from the metadata."""

    source = "user/fake"
    root = None

    def __init__(self) -> None:
        from types import SimpleNamespace

        from benchtop_core.compat import EpisodeInfo, FeatureSpec

        joint = FeatureSpec("float32", (6,), JOINT_NAMES)
        counter = FeatureSpec("int64", (1,), None)
        self.features = {
            "observation.state": joint,
            "timestamp": FeatureSpec("float32", (1,), None),
            "frame_index": counter,
            "episode_index": counter,
            "index": counter,
            "observation.images.front": FeatureSpec("video", (8, 8, 3), None),
            "language": FeatureSpec("string", (1,), None),
        }
        self.episodes = (EpisodeInfo(0, 2, ("t",), 0, 2), EpisodeInfo(1, 3, ("t",), 2, 5))
        self.info = SimpleNamespace(
            codebase_version="v3.0", fps=30, robot_type="so_follower", total_episodes=3, total_frames=6
        )
        self.asked: list[str] = []
        self.stats = {"observation.state": {"mean": np.zeros(6, np.float32)}}

    def columns(self, names: list[str]) -> dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]]:
        self.asked = list(names)
        episode = np.array([1, 0, 2, 1, 0, 1])
        index = np.array([4, 1, 5, 2, 0, 3])
        frame = np.array([2, 1, 0, 0, 0, 1])
        table = {
            "observation.state": np.repeat(index[:, None], 6, axis=1).astype(np.float32),
            "timestamp": (frame / 30).astype(np.float32),
            "frame_index": frame,
            "episode_index": episode,
            "index": index,
        }
        return {name: table[name] for name in names}


def test_from_view_groups_rows_by_episode_in_index_order() -> None:
    from benchtop_data import from_view

    view = _FakeView()
    dataset = from_view(view)  # type: ignore[arg-type]
    assert "observation.images.front" not in view.asked
    assert "language" not in view.asked
    assert dataset.repo_id == "user/fake"
    assert dataset.path is None
    assert [(e.index, e.length, e.declared_length) for e in dataset.episodes] == [
        (0, 2, 2),
        (1, 3, 3),
        (2, 1, None),
    ]
    assert dataset.episodes[1].values["observation.state"][:, 0].tolist() == [2.0, 3.0, 4.0]
    assert dataset.stats is not None
    assert dataset.stats["observation.state"]["mean"].dtype == np.float64
    assert not dataset.has_video
    assert dataset.camera_names == ("observation.images.front",)
    frames = dataset.episodes[1].frame_index
    assert frames is not None
    assert frames.tolist() == [0, 1, 2]


def test_failed_episodes_written_by_lerobot_are_found(tmp_path: Path, offline: None) -> None:
    clean = synthetic_dataset(N_EPISODES, seed=11, success_labels=True)
    failed = np.zeros((clean.episodes[3].length, 1))
    root = _write(tmp_path / "failed", replace_episode(clean, 3, **{SUCCESS: failed}))
    report = diagnose(root, only=["D9"])
    assert [(f.title, f.episodes) for f in report.findings] == [("Failed episodes included", (3,))]
    assert f"--root {root}" in report.findings[0].fix

    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        '{"schema_version": 1, "episodes": [{"episode_index": 3, "success": true}]}', encoding="utf-8"
    )
    relabelled = diagnose(root, only=["D9"], annotations=annotations)
    assert [(f.title, f.episodes) for f in relabelled.findings] == [
        (f"Annotations and {SUCCESS} disagree", (3,))
    ]


class _ResizingView:
    """Enough of `DatasetView` for `measure_video`: one camera whose frames change size in one episode.

    `camera_frames` takes a position in `episodes`, as `DatasetView.camera_frames` does; `read` records the
    episode index behind each position it was asked for.
    """

    source = "user/resizing"
    camera_keys = ("observation.images.front",)

    def __init__(self, episodes: tuple[int, ...], resizing: int | None = 1) -> None:
        from types import SimpleNamespace

        self.episodes = tuple(SimpleNamespace(index=index) for index in episodes)
        self.resizing = resizing
        self.read: list[int] = []

    def camera_frames(
        self, episode: int, camera: str
    ) -> Iterator[np.ndarray[tuple[int, ...], np.dtype[np.uint8]]]:
        index = self.episodes[episode].index
        self.read.append(index)
        yield np.zeros((8, 8, 3), np.uint8)
        yield np.zeros((6, 8, 3) if index == self.resizing else (8, 8, 3), np.uint8)


def test_measure_video_explains_frames_that_change_size() -> None:
    dataset = synthetic_dataset(2, seed=3)
    with pytest.raises(BenchtopError) as raised:
        measure_video(cast("DatasetView", _ResizingView((0, 1))), dataset)
    message = str(raised.value)
    assert "Cannot measure the observation.images.front frames of episode 1 in user/resizing." in message
    assert "frame 1 is (6, 8), but the first frame was (8, 8)" in message
    assert "diagnose without video=True" in message


def test_measure_video_leaves_episodes_the_metadata_does_not_list() -> None:
    measured = measure_video(cast("DatasetView", _ResizingView((0,))), synthetic_dataset(2, seed=3))
    assert set(measured.episodes[0].cameras) == {"observation.images.front"}
    assert measured.episodes[0].cameras["observation.images.front"].n_frames == 2
    assert not measured.episodes[1].cameras
    assert measured.unmeasured == (1,)


def test_measure_video_reads_every_listed_episode_after_a_gap() -> None:
    """meta/episodes lists 0 and 2 for data episodes 0–2: episode 2 sits at position 1 and is read there,
    never episode 1's or another episode's frames (S34 review and cross-review regressions)."""
    view = _ResizingView((0, 2), resizing=None)
    measured = measure_video(cast("DatasetView", view), synthetic_dataset(3, seed=3))
    assert view.read == [0, 2]
    assert [bool(e.cameras) for e in measured.episodes] == [True, False, True]
    assert measured.unmeasured == (1,)


def test_measure_video_reads_by_position_when_nothing_is_at_position_zero() -> None:
    view = _ResizingView((1, 2), resizing=None)
    measured = measure_video(cast("DatasetView", view), synthetic_dataset(3, seed=3))
    assert view.read == [1, 2]
    assert measured.unmeasured == (0,)


def test_measure_video_leaves_an_episode_listed_twice_unmeasured() -> None:
    view = _ResizingView((0, 1, 1), resizing=None)
    measured = measure_video(cast("DatasetView", view), synthetic_dataset(2, seed=3))
    assert view.read == [0]
    assert measured.unmeasured == (1,)


def test_vision_checks_say_why_no_frames_were_read() -> None:
    from benchtop_core.compat import FeatureSpec

    dataset = synthetic_dataset(3, seed=3)
    camera = FeatureSpec("video", (8, 8, 3), ("height", "width", "channels"))
    dataset = replace(dataset, features={**dataset.features, "observation.images.front": camera})
    measured = measure_video(cast("DatasetView", _ResizingView((1, 2), resizing=None)), dataset)
    assert measured.has_video
    assert measured.unmeasured == (0,)
    for check in diagnose(measured, only=["D13", "D14", "D15"]).checks:
        assert check.status == "skipped"
        assert check.skipped_reason is not None
        assert "the camera frames of episode 0 could not be read" in check.skipped_reason
        assert "does not list each of them exactly once (see D1)" in check.skipped_reason


def test_from_view_records_duplicate_listings() -> None:
    from benchtop_data import from_view

    view = _FakeView()
    view.episodes = (view.episodes[0], view.episodes[1], view.episodes[1])  # type: ignore[assignment]
    dataset = from_view(view)  # type: ignore[arg-type]
    assert dataset.duplicate_listings == (1,)
