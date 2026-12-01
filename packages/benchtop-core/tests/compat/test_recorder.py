# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`DatasetRecorder`: LeRobotDataset v3 round trips, schema, checkpoints, resume and crash roll back."""

from __future__ import annotations

import doctest
import gc
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_core.compat import DatasetRecorder, FeatureSpec, RecordingLog, _recorder, open_dataset
from benchtop_core.compat._recorder_files import LOG_FILE, quiet, reopen
from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from pydantic import JsonValue

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
FEATURES = {
    "observation.state": FeatureSpec("float32", (6,), JOINTS),
    "observation.environment_state": FeatureSpec(
        "float32", (7,), tuple(f"cube.{c}" for c in ["x", "y", "z", "qw", "qx", "qy", "qz"])
    ),
    "action": FeatureSpec("float32", (6,), JOINTS),
}
CONFIG: dict[str, JsonValue] = {"kind": "test", "task": "reach", "cameras": []}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _frame(episode: int, step: int) -> dict[str, Any]:
    value = np.float32(100 * episode + step)
    return {
        "observation.state": np.full(6, value, np.float32),
        "observation.environment_state": np.full(7, -value, np.float32),
        "action": np.full(6, value + 0.5, np.float32),
        "task": f"task {episode % 2}",
    }


def _episode(rec: DatasetRecorder, episode: int, length: int = 4) -> int:
    for step in range(length):
        rec.add_frame(_frame(episode, step))
    return rec.save_episode({"seed": episode, "length": length})


def _create(root: Path, **kwargs: Any) -> DatasetRecorder:
    options: dict[str, Any] = {"repo_id": "local/test", "fps": 30, "features": FEATURES, "config": CONFIG}
    return DatasetRecorder.create(root, **{**options, **kwargs})


def _states(root: Path) -> list[float]:
    view = open_dataset(root)
    return [float(view.frame(i)["observation.state"][0]) for i in range(len(view))]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "ds"


def test_round_trip_through_lerobot(root: Path) -> None:
    with _create(root) as rec:
        assert _episode(rec, 0) == 0
        for step in range(3):
            rec.add_frame(_frame(9, step))
        rec.discard_episode({"seed": 9, "outcome": "failure"})
        assert _episode(rec, 1, length=5) == 1
        rec.close(complete=True)
    view = open_dataset(root)
    assert view.info.total_episodes == 2
    assert view.info.total_frames == 9
    assert [ep.length for ep in view.episodes] == [4, 5]
    assert view.tasks == ("task 0", "task 1")
    frame = view.frame(4)
    np.testing.assert_array_equal(frame["observation.state"], np.full(6, 100, np.float32))
    np.testing.assert_array_equal(frame["observation.environment_state"], np.full(7, -100, np.float32))
    np.testing.assert_array_equal(frame["action"], np.full(6, 100.5, np.float32))
    log = DatasetRecorder.read_log(root)
    assert log.episodes == ({"seed": 0, "length": 4}, {"seed": 1, "length": 5})
    assert log.discarded == ({"seed": 9, "outcome": "failure"},)
    assert log.complete
    assert log.config == CONFIG
    assert log.checkpoint == 1
    assert "meta/info.json" in log.files
    assert not any(name.startswith("meta/benchtop") for name in log.files)


def test_schema_matches_the_features(root: Path) -> None:
    with _create(root) as rec:
        _episode(rec, 0)
    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["codebase_version"].startswith("v3.")
    assert info["fps"] == 30
    assert info["robot_type"] == "so_follower"
    for key, spec in FEATURES.items():
        assert info["features"][key]["dtype"] == spec.dtype
        assert tuple(info["features"][key]["shape"]) == spec.shape
        assert tuple(info["features"][key]["names"]) == spec.names
    assert (
        open_dataset(root).features["observation.environment_state"]
        == FEATURES["observation.environment_state"]
    )


def test_checkpoint_and_resume_append_without_touching_saved_files(root: Path) -> None:
    with _create(root) as rec:
        _episode(rec, 0)
        rec.checkpoint()
        _episode(rec, 1)
    sizes = DatasetRecorder.read_log(root).files
    with DatasetRecorder.resume(root, config=CONFIG) as rec:
        assert rec.num_episodes == 2
        _episode(rec, 2)
    log = DatasetRecorder.read_log(root)
    for name, size in sizes.items():
        if name not in {"meta/info.json", "meta/stats.json", "meta/tasks.parquet"}:
            assert (root / name).stat().st_size == size, name
    assert [ep["seed"] for ep in log.episodes] == [0, 1, 2]
    assert _states(root) == [100 * e + s for e in range(3) for s in range(4)]
    assert log.checkpoint == 3
    assert [p.name for p in (root / "meta" / "benchtop").glob("checkpoint-*")] == ["checkpoint-3"]


def test_resume_of_a_dataset_without_episodes(root: Path) -> None:
    with _create(root) as rec:
        rec.add_frame(_frame(0, 0))
        rec.discard_episode({"seed": 0})
    with DatasetRecorder.resume(root, config=CONFIG) as rec:
        assert rec.num_episodes == 0
        _episode(rec, 1)
    assert _states(root) == [100.0, 101.0, 102.0, 103.0]
    assert DatasetRecorder.read_log(root).discarded == ({"seed": 0},)


def test_resume_with_other_settings_is_refused(root: Path) -> None:
    with _create(root) as rec:
        _episode(rec, 0)
    with pytest.raises(BenchtopError, match=r"task: \"reach\" then, \"push\" now") as error:
        DatasetRecorder.resume(root, config={**CONFIG, "task": "push"})
    assert "same command" in error.value.fix
    with pytest.raises(BenchtopError, match="extra"):
        DatasetRecorder.resume(root, config={**CONFIG, "extra": 1})


def test_create_refuses_a_folder_with_files_and_accepts_an_empty_one(root: Path) -> None:
    root.mkdir()
    with _create(root) as rec:
        _episode(rec, 0)
    with pytest.raises(BenchtopError, match="already exists and is not empty"):
        _create(root)
    assert DatasetRecorder.exists(root)
    assert not DatasetRecorder.exists(root.parent)


def test_mixed_camera_storage_is_refused(root: Path) -> None:
    features = {
        **FEATURES,
        "observation.images.front": FeatureSpec("video", (32, 32, 3), ("height", "width", "channels")),
        "observation.images.wrist": FeatureSpec("image", (32, 32, 3), ("height", "width", "channels")),
    }
    with pytest.raises(BenchtopError, match="video and others as images"):
        _create(root, features=features)
    assert not root.exists()


def test_lerobot_rejections_become_benchtop_errors(root: Path) -> None:
    with pytest.raises(BenchtopError, match="could not create"):
        _create(
            root,
            features={
                "observation.state": FeatureSpec("float32", (6,), JOINTS),
                "bad/key": FEATURES["action"],
            },
        )


def test_misuse_is_reported(root: Path) -> None:
    rec = _create(root)
    with pytest.raises(BenchtopError, match="without frames"):
        rec.save_episode({})
    rec.add_frame(_frame(0, 0))
    with pytest.raises(BenchtopError, match="middle of an episode"):
        rec.checkpoint()
    rec.close()
    rec.close()  # idempotent
    with pytest.raises(BenchtopError, match="is closed"):
        rec.add_frame(_frame(0, 1))
    assert DatasetRecorder.read_log(root).episodes == ()


def test_an_exception_inside_the_block_keeps_saved_episodes(root: Path) -> None:
    def record() -> None:
        with _create(root) as rec:
            _episode(rec, 0)
            rec.add_frame(_frame(1, 0))
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        record()
    assert _states(root) == [0.0, 1.0, 2.0, 3.0]
    assert not DatasetRecorder.read_log(root).complete


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (None, "has no recording log"),
        ("{not json", "damaged"),
        ('{"schema_version": 1, "repo_id": "x/y", "config": {}, "episodes": "no"}', "not valid"),
        ('{"schema_version": 9, "repo_id": "x/y", "config": {}}', "not valid"),
    ],
)
def test_bad_logs_are_reported(root: Path, content: str | None, match: str) -> None:
    (root / LOG_FILE).parent.mkdir(parents=True)
    if content is not None:
        (root / LOG_FILE).write_text(content)
    with pytest.raises(BenchtopError, match=match):
        DatasetRecorder.read_log(root)


def test_roll_back_refuses_edited_checkpointed_files(root: Path) -> None:
    with _create(root) as rec:
        _episode(rec, 0)
    data = next((root / "data").rglob("*.parquet"))
    data.write_bytes(data.read_bytes() + b"x")
    with pytest.raises(BenchtopError, match="beyond a roll back"):
        DatasetRecorder.resume(root, config=CONFIG)
    data.unlink()
    with pytest.raises(BenchtopError, match="beyond a roll back"):
        DatasetRecorder.resume(root, config=CONFIG)


_CRASH = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[2])
    import test_recorder as t
    rec = t._create(Path(sys.argv[1]))
    t._episode(rec, 0)
    t._episode(rec, 1)
    rec.checkpoint()
    t._episode(rec, 2)          # saved after the checkpoint: its parquet file never gets a footer
    rec.add_frame(t._frame(3, 0))
    os._exit(3)                 # no clean-up at all, like a killed process
    """
)


def test_a_hard_crash_rolls_back_to_the_last_checkpoint(root: Path) -> None:
    here = str(Path(__file__).parent)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _CRASH, str(root), here], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 3, proc.stderr[-2000:]
    assert DatasetRecorder.read_log(root).checkpoint == 1
    with DatasetRecorder.resume(root, config=CONFIG) as rec:
        assert rec.num_episodes == 2
        _episode(rec, 5)
    assert _states(root) == [100 * e + s for e in (0, 1, 5) for s in range(4)]
    assert [ep["seed"] for ep in DatasetRecorder.read_log(root).episodes] == [0, 1, 5]
    assert open_dataset(root).info.total_episodes == 3


def test_quiet_restores_logging_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import av.logging
    from datasets.utils import logging as hf_logging  # type: ignore[import-untyped]

    monkeypatch.delenv("SVT_LOG", raising=False)
    before = av.logging.get_level()
    with quiet():
        assert os.environ["SVT_LOG"] == "1"
        assert not hf_logging.is_progress_bar_enabled()
    assert "SVT_LOG" not in os.environ
    assert av.logging.get_level() == before
    assert hf_logging.is_progress_bar_enabled()
    monkeypatch.setenv("SVT_LOG", "3")
    with quiet():
        assert os.environ["SVT_LOG"] == "3"
    assert os.environ["SVT_LOG"] == "3"


def test_recording_log_schema_is_versioned() -> None:
    log = RecordingLog(repo_id="local/x", config={})
    assert log.schema_version == 1
    assert RecordingLog.model_validate_json(log.model_dump_json()) == log


_EARLY_CRASH = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[2])
    import test_recorder as t
    rec = t._create(Path(sys.argv[1]))
    t._episode(rec, 0)          # saved, but no checkpoint yet
    os._exit(3)
    """
)


def test_a_crash_before_the_first_checkpoint_rolls_back_to_the_empty_dataset(root: Path) -> None:
    here = str(Path(__file__).parent)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _EARLY_CRASH, str(root), here],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3, proc.stderr[-2000:]
    with DatasetRecorder.resume(root, config=CONFIG) as rec:
        assert rec.num_episodes == 0
        _episode(rec, 7)
    assert _states(root) == [700.0, 701.0, 702.0, 703.0]
    assert [ep["seed"] for ep in DatasetRecorder.read_log(root).episodes] == [7]


def test_an_interrupted_save_is_never_checkpointed(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _create(root)
    _episode(rec, 0)
    rec.checkpoint()

    def interrupted(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    # LeRobot has written the frames when it updates the metadata; stop it there.
    monkeypatch.setattr(rec._dataset.meta, "save_episode", interrupted)
    with pytest.raises(KeyboardInterrupt), rec:
        _episode(rec, 1)
    assert DatasetRecorder.read_log(root).checkpoint == 1
    del rec
    gc.collect()
    with DatasetRecorder.resume(root, config=CONFIG) as resumed:
        assert resumed.num_episodes == 1
        _episode(resumed, 2)
    assert _states(root) == [100 * e + s for e in (0, 2) for s in range(4)]
    assert [ep["seed"] for ep in DatasetRecorder.read_log(root).episodes] == [0, 2]


def test_two_recorders_cannot_share_a_folder(root: Path) -> None:
    first = _create(root)
    with pytest.raises(BenchtopError, match="Another recording is writing"):
        DatasetRecorder.resume(root, config=CONFIG)
    first.close()
    with DatasetRecorder.resume(root, config=CONFIG) as second:
        assert second.num_episodes == 0


def test_resume_needs_the_checkpoint_backup(root: Path) -> None:
    with _create(root) as rec:
        _episode(rec, 0)
    shutil.rmtree(root / "meta" / "benchtop" / "checkpoint-1")
    with pytest.raises(BenchtopError, match="no backup for its checkpoint 1"):
        DatasetRecorder.resume(root, config=CONFIG)


def test_reopen_never_falls_back_to_the_hub(root: Path) -> None:
    with _create(root) as rec:
        _episode(rec, 0)
    (root / "meta" / "info.json").unlink()
    with pytest.raises(BenchtopError, match=r"no meta/info\.json"):
        reopen(root, "local/test")
    (root / "meta" / "info.json").write_text("{}")
    with pytest.raises(BenchtopError, match="could not reopen"):
        reopen(root, "local/test")


def test_docstring_example_runs() -> None:
    result = doctest.testmod(_recorder, optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.attempted > 0
    assert result.failed == 0


_HOLD = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    sys.path.insert(0, sys.argv[2])
    import test_recorder as t
    rec = t._create(Path(sys.argv[1]))
    print("ready", flush=True)
    time.sleep(60)
    """
)


def test_resume_takes_the_lock_before_reading_the_log(root: Path) -> None:
    here = str(Path(__file__).parent)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    with subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(root), here], env=env, stdout=subprocess.PIPE, text=True
    ) as holder:
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "ready"
            # Even a broken backup must not be reported before the lock: the other process owns the folder.
            shutil.rmtree(root / "meta" / "benchtop" / "checkpoint-0")
            with pytest.raises(BenchtopError, match="Another recording is writing"):
                DatasetRecorder.resume(root, config=CONFIG)
        finally:
            holder.kill()


def test_resume_of_a_folder_without_a_log_creates_no_lock(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="has no recording log"):
        DatasetRecorder.resume(tmp_path, config=CONFIG)
    assert not (tmp_path / "meta").exists()
