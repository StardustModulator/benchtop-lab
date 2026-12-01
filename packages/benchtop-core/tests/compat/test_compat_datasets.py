# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`open_dataset()` on a tiny LeRobot v3 dataset built in the test (no network)."""

import json
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

from benchtop_core import compat
from benchtop_core.errors import BenchtopError

JOINT_NAMES = tuple(
    f"{joint}.pos"
    for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
)
EPISODE_LENGTHS = (4, 6)
TASKS = ("reach the red cube", "reach the blue cube")
CAMERA = "observation.images.front"
SIDE = 64


def _state(episode: int, step: int) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    return np.full(6, 10 * episode + step, np.float32)


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    """Fail loudly instead of touching the network: the unit suite must run offline."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory: pytest.TempPathFactory, offline: None) -> Path:
    """Two short SO-101-shaped episodes with one small camera, written with LeRobot's own writer.

    The camera is 64 by 64: LeRobot's AV1 encoder (SVT-AV1) kills the process with SIGFPE on 16 by 16 frames.
    """
    from lerobot.datasets import LeRobotDataset

    root = tmp_path_factory.mktemp("datasets") / "tiny"
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        CAMERA: {"dtype": "video", "shape": (SIDE, SIDE, 3), "names": ["height", "width", "channels"]},
    }
    dataset = LeRobotDataset.create(
        "local/tiny", fps=30, features=features, root=root, robot_type="so_follower"
    )
    for episode, length in enumerate(EPISODE_LENGTHS):
        for step in range(length):
            dataset.add_frame(
                {
                    "observation.state": _state(episode, step),
                    "action": _state(episode, step) + 1,
                    CAMERA: np.full((SIDE, SIDE, 3), 200 if episode else 40, np.uint8),
                    "task": TASKS[episode],
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return root


@pytest.fixture(scope="module")
def view(tiny_dataset: Path) -> compat.DatasetView:
    return compat.open_dataset(tiny_dataset)


def test_info(view: compat.DatasetView, tiny_dataset: Path) -> None:
    assert view.info == compat.DatasetInfo(
        codebase_version="v3.0",
        fps=30,
        robot_type="so_follower",
        total_episodes=2,
        total_frames=10,
        total_tasks=2,
        splits={"train": "0:2"},
    )
    assert len(view) == 10
    assert view.root == tiny_dataset
    assert view.source == str(tiny_dataset)
    assert "episodes=2" in repr(view)


def test_accepts_a_string_path(tiny_dataset: Path) -> None:
    assert compat.open_dataset(str(tiny_dataset)).info.total_frames == 10


def test_features(view: compat.DatasetView) -> None:
    assert view.features["observation.state"] == compat.FeatureSpec("float32", (6,), JOINT_NAMES)
    assert view.features["action"].names == JOINT_NAMES
    camera = view.features[CAMERA]
    assert (camera.dtype, camera.shape, camera.is_camera) == ("video", (SIDE, SIDE, 3), True)
    assert not view.features["action"].is_camera
    assert view.camera_keys == (CAMERA,)
    assert view.features["timestamp"].names is None
    assert {"timestamp", "frame_index", "episode_index", "index", "task_index"} <= set(view.features)


def test_episodes_and_tasks(view: compat.DatasetView) -> None:
    assert view.tasks == TASKS
    assert view.episodes == (
        compat.EpisodeInfo(index=0, length=4, tasks=(TASKS[0],), start=0, stop=4),
        compat.EpisodeInfo(index=1, length=6, tasks=(TASKS[1],), start=4, stop=10),
    )


def test_stats(view: compat.DatasetView) -> None:
    expected = np.mean([_state(e, s) + 1 for e, n in enumerate(EPISODE_LENGTHS) for s in range(n)], axis=0)
    assert np.allclose(view.stats["action"]["mean"], expected)
    assert {"mean", "std", "min", "max"} <= set(view.stats["action"])
    assert CAMERA in view.stats


def test_frame_without_images(view: compat.DatasetView) -> None:
    frame = view.frame(5)
    state = frame["observation.state"]
    assert isinstance(state, np.ndarray)
    assert state.dtype == np.float32
    assert np.array_equal(state, _state(1, 1))
    assert np.array_equal(frame["action"], _state(1, 1) + 1)
    assert int(np.asarray(frame["episode_index"])) == 1
    assert int(np.asarray(frame["frame_index"])) == 1
    assert frame["task"] == TASKS[1]
    assert CAMERA not in frame


def test_frame_with_images_is_hwc_uint8(view: compat.DatasetView) -> None:
    frame = view.frame(0, images=True)
    image = frame[CAMERA]
    assert isinstance(image, np.ndarray)
    assert image.shape == (SIDE, SIDE, 3)
    assert image.dtype == np.uint8
    assert abs(float(image.mean()) - 40) < 6  # lossy video codec
    assert abs(float(np.asarray(view.frame(9, images=True)[CAMERA]).mean()) - 200) < 6
    assert frame["task"] == TASKS[0]


@pytest.fixture(scope="module")
def image_view(tmp_path_factory: pytest.TempPathFactory, offline: None) -> compat.DatasetView:
    """One episode whose camera is stored as `image` (PNG frames), not `video`."""
    from lerobot.datasets import LeRobotDataset

    root = tmp_path_factory.mktemp("datasets") / "tiny-images"
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINT_NAMES)},
        CAMERA: {"dtype": "image", "shape": (SIDE, SIDE, 3), "names": ["height", "width", "channels"]},
    }
    dataset = LeRobotDataset.create("local/tiny-images", fps=30, features=features, root=root)
    for step in range(3):
        image = np.full((SIDE, SIDE, 3), 200, np.uint8)
        image[0, 0] = (step, 0, 255)  # exact values survive the lossless PNG round trip
        dataset.add_frame({"observation.state": _state(0, step), CAMERA: image, "task": TASKS[0]})
    dataset.save_episode()
    dataset.finalize()
    return compat.open_dataset(root)


def test_image_features_come_back_as_hwc_uint8(image_view: compat.DatasetView) -> None:
    assert image_view.camera_keys == (CAMERA,)
    image = image_view.frame(2, images=True)[CAMERA]
    assert isinstance(image, np.ndarray)
    assert image.shape == (SIDE, SIDE, 3)
    assert image.dtype == np.uint8
    assert image[1, 1].tolist() == [200, 200, 200]
    assert image[0, 0].tolist() == [2, 0, 255]


def test_image_features_are_left_out_without_images(image_view: compat.DatasetView) -> None:
    frame = image_view.frame(1)
    assert CAMERA not in frame
    assert np.array_equal(frame["observation.state"], _state(0, 1))


def test_episode_frames(view: compat.DatasetView) -> None:
    frames = list(view.episode_frames(1))
    assert len(frames) == 6
    assert [int(np.asarray(frame["frame_index"])) for frame in frames] == list(range(6))
    assert all(frame["task"] == TASKS[1] for frame in frames)
    assert np.array_equal(frames[-1]["observation.state"], _state(1, 5))


def test_columns_read_whole_columns_in_dataset_order(view: compat.DatasetView) -> None:
    columns = view.columns(["observation.state", "timestamp", "episode_index", "frame_index", "timestamp"])
    assert list(columns) == ["observation.state", "timestamp", "episode_index", "frame_index"]
    assert columns["observation.state"].shape == (10, 6)
    assert columns["observation.state"].dtype == np.float32
    assert columns["episode_index"].tolist() == [0] * 4 + [1] * 6
    assert columns["frame_index"].tolist() == [*range(4), *range(6)]
    assert np.allclose(columns["timestamp"][4:], np.arange(6) / 30)
    expected = np.stack([_state(e, s) for e, n in enumerate(EPISODE_LENGTHS) for s in range(n)])
    assert np.array_equal(columns["observation.state"], expected)
    with pytest.raises(ValueError, match="read-only"):
        columns["observation.state"][0, 0] = 1.0
    assert view.columns([]) == {}


def test_columns_refuse_unknown_and_camera_features(view: compat.DatasetView) -> None:
    with pytest.raises(KeyError, match="not features"):
        view.columns(["observation.velocity"])
    with pytest.raises(ValueError, match="camera features"):
        view.columns([CAMERA])


@pytest.mark.parametrize("index", [-1, 10, 10_000, True])
def test_frame_index_out_of_range(view: compat.DatasetView, index: int) -> None:
    with pytest.raises(IndexError, match="out of range"):
        view.frame(index)


@pytest.mark.parametrize("episode", [-1, 2, True])
def test_episode_out_of_range(view: compat.DatasetView, episode: int) -> None:
    with pytest.raises(IndexError, match="out of range"):
        next(view.episode_frames(episode))


def test_the_view_is_read_only(view: compat.DatasetView, tiny_dataset: Path) -> None:
    before = {path: path.stat().st_mtime_ns for path in tiny_dataset.rglob("*") if path.is_file()}
    with pytest.raises(TypeError):
        view.features["extra"] = view.features["action"]  # type: ignore[index]
    with pytest.raises(TypeError):
        view.stats["action"]["mean"] = np.zeros(6)  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        view.stats["action"]["mean"][0] = 1.0
    with pytest.raises(AttributeError):
        view.info.fps = 60  # type: ignore[misc]
    assert not {
        name for name in dir(view) if name.startswith(("add_", "save_", "push_", "write", "finalize"))
    }
    view.frame(3, images=True)
    after = {path: path.stat().st_mtime_ns for path in tiny_dataset.rglob("*") if path.is_file()}
    assert after == before


def test_a_folder_that_is_not_a_dataset(tmp_path: Path, offline: None) -> None:
    (tmp_path / "data").mkdir()
    with pytest.raises(BenchtopError, match="not a LeRobot dataset") as caught:
        compat.open_dataset(tmp_path)
    assert "meta/info.json" in caught.value.what


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_value_is_not_the_current_folder(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).parent)
    with pytest.raises(BenchtopError, match="No dataset was given"):
        compat.open_dataset(value)


@pytest.mark.parametrize("value", ["./does/not/exist", "nope", "a/b/c"])
def test_a_path_that_does_not_exist(value: str, offline: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).parent)
    with pytest.raises(BenchtopError, match="No dataset found") as caught:
        compat.open_dataset(value)
    assert "lerobot/pusht" in caught.value.fix


def test_a_hub_id_that_cannot_be_fetched(
    offline: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path))
    with pytest.raises(BenchtopError, match="Could not read the dataset 'benchtop-lab/missing'") as caught:
        compat.open_dataset("benchtop-lab/missing")
    assert "benchtop doctor" in caught.value.fix


def test_a_dataset_from_another_format_version(tiny_dataset: Path, tmp_path: Path, offline: None) -> None:
    old = tmp_path / "old"
    (old / "meta").mkdir(parents=True)
    info = json.loads((tiny_dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    info["codebase_version"] = "v2.1"
    (old / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (old / "meta" / "stats.json").write_text(
        (tiny_dataset / "meta" / "stats.json").read_text(), encoding="utf-8"
    )
    with pytest.raises(BenchtopError, match="format this LeRobot cannot read") as caught:
        compat.open_dataset(old)
    assert "convert" in caught.value.fix


def test_damaged_metadata(tmp_path: Path, offline: None) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(BenchtopError, match="Could not open the dataset") as caught:
        compat.open_dataset(tmp_path)
    assert "damaged" in caught.value.cause


def test_an_unsupported_lerobot_is_refused_before_reading(
    tiny_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_version = metadata.version
    monkeypatch.setattr(
        metadata, "version", lambda name: "0.8.0" if name == "lerobot" else real_version(name)
    )
    with pytest.raises(BenchtopError, match=r"LeRobot 0\.8\.0"):
        compat.open_dataset(tiny_dataset)


@pytest.mark.network
def test_opens_pusht_metadata_from_the_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    view = compat.open_dataset("lerobot/pusht")
    assert view.root is None
    assert view.info.codebase_version == "v3.0"
    assert view.info.total_episodes == len(view.episodes) > 100
    assert view.info.total_frames == view.episodes[-1].stop
    assert {"observation.state", "action"} <= set(view.features)
    assert view.tasks


def test_camera_frames_decode_one_camera_in_order(view: compat.DatasetView) -> None:
    for episode, (length, level) in enumerate(zip(EPISODE_LENGTHS, (40, 200), strict=True)):
        frames = list(view.camera_frames(episode, CAMERA, batch=4))
        assert len(frames) == length
        assert all(frame.shape == (SIDE, SIDE, 3) and frame.dtype == np.uint8 for frame in frames)
        assert all(abs(float(frame.mean()) - level) < 6 for frame in frames)  # lossy video codec


def test_camera_frames_match_frame_by_frame_reads(view: compat.DatasetView) -> None:
    batched = list(view.camera_frames(1, CAMERA, batch=4))
    single = [np.asarray(frame[CAMERA]) for frame in view.episode_frames(1, images=True)]
    assert all(np.array_equal(a, b) for a, b in zip(batched, single, strict=True))


def _rewrite_episode_rows(source: Path, target: Path, rows: list[int]) -> Path:
    """Copy a dataset and rewrite its `meta/episodes` table with `rows` of the original, in that order."""
    import shutil

    import pyarrow.parquet as pq  # type: ignore[import-untyped]  # (LeRobot's own dependency, untyped)

    shutil.copytree(source, target)
    (table_path,) = sorted((target / "meta" / "episodes").rglob("*.parquet"))
    pq.write_table(pq.read_table(table_path).take(rows), table_path)
    return target


def test_camera_frames_find_each_episodes_row_when_rows_are_not_in_order(
    tiny_dataset: Path, tmp_path: Path
) -> None:
    """Regression (S34 cross-review): rows 1, 0 used to give episode 0 the offset of episode 1's film."""
    view = compat.open_dataset(_rewrite_episode_rows(tiny_dataset, tmp_path / "reversed", [1, 0]))
    assert [episode.index for episode in view.episodes] == [0, 1]
    for episode, (length, level) in enumerate(zip(EPISODE_LENGTHS, (40, 200), strict=True)):
        frames = list(view.camera_frames(episode, CAMERA))
        assert len(frames) == length
        assert all(abs(float(frame.mean()) - level) < 6 for frame in frames)


def test_camera_frames_refuse_an_episode_listed_twice(tiny_dataset: Path, tmp_path: Path) -> None:
    view = compat.open_dataset(_rewrite_episode_rows(tiny_dataset, tmp_path / "twice", [0, 0, 1]))
    with pytest.raises(BenchtopError, match="lists episode 0 2 times") as caught:
        next(view.camera_frames(0, CAMERA))
    assert "meta/episodes" in caught.value.fix


def test_camera_frames_of_image_features(image_view: compat.DatasetView) -> None:
    frames = list(image_view.camera_frames(0, CAMERA))
    assert [frame[0, 0].tolist() for frame in frames] == [[step, 0, 255] for step in range(len(frames))]


def test_camera_frames_reject_unknown_cameras_and_episodes(view: compat.DatasetView) -> None:
    with pytest.raises(KeyError, match="not a camera"):
        next(view.camera_frames(0, "observation.state"))
    with pytest.raises(KeyError, match="not a camera"):
        next(view.camera_frames(0, "observation.images.side"))
    with pytest.raises(IndexError, match="out of range"):
        next(view.camera_frames(2, CAMERA))
    with pytest.raises(IndexError, match="out of range"):
        next(view.camera_frames(True, CAMERA))
