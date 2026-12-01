# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a LeRobotDataset v3 episode by episode: resumable, with metadata for every episode (ADR-030).

LeRobot's own writer (`LeRobotDataset.create` / `.resume`, `add_frame`, `save_episode`, `finalize`) does the
encoding. A `DatasetRecorder` adds three things a long recording needs:

- **Per-episode metadata.** `save_episode(metadata)` stores a JSON object with the episode (for demos: the
  seed, the initial object poses, the route) in `meta/benchtop/recording.json`, the dataset's *recording log*,
  and `discard_episode(metadata)` records an episode that was left out (for demos: a failed one).
- **Checkpoints.** Parquet files are only valid once LeRobot closes them, so the recorder finalizes the
  dataset every few episodes (`checkpoint()`), writes the log with a manifest of every file and its size, and
  reopens the dataset. LeRobot appends to new files after a reopen, so it never writes a checkpointed file
  again.
- **Resume and roll back.** `DatasetRecorder.resume(root, config)` checks that the recording settings match,
  deletes whatever a crash left after the last checkpoint (files not in the manifest, half-written episodes),
  restores the three metadata files LeRobot rewrites in place, and continues.

The log is replaced atomically, and the metadata backup of checkpoint `n` lives in its own folder until the
log that names it is on disk, so a crash at any moment leaves a consistent checkpoint to return to.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from pydantic import JsonValue, ValidationError

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import VersionedModel, format_validation_error

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import TracebackType

    from benchtop_core.compat._datasets import FeatureSpec

__all__ = ["DatasetRecorder", "RecordingLog"]

LOG_DIR: Final = Path("meta") / "benchtop"
"""Where the recorder keeps its files, inside the dataset; LeRobot ignores this folder."""
LOG_FILE: Final = LOG_DIR / "recording.json"
_MUTABLE: Final = (Path("meta") / "info.json", Path("meta") / "stats.json", Path("meta") / "tasks.parquet")
"""The files LeRobot rewrites in place after a reopen; everything else is only ever added."""
_CHECKPOINT_DIR: Final = "checkpoint-"
_SVT_ERRORS: Final = "1"
"""SVT-AV1's `SVT_LOG` level for errors only. Its default (3) prints the encoder settings, and its one warning
is about the preset LeRobot asks for ("Preset M12 is mapped to M10"), which a learner cannot act on."""


class RecordingLog(VersionedModel):
    """The recording log, `meta/benchtop/recording.json`: settings, episode metadata and the last checkpoint.

    Attributes:
        schema_version: Version of this document.
        repo_id: The dataset's LeRobot `repo_id`.
        config: The recording settings (for demos: task, cameras, image size, region, seeds). A resume must
            use the same settings, so every episode of a dataset was recorded the same way.
        episodes: Metadata of each saved episode; entry `i` describes LeRobot episode `i`.
        discarded: Metadata of each episode that was recorded and left out, in order.
        complete: Whether the recording finished (`close(complete=True)`).
        checkpoint: Number of the last checkpoint (`0` before the first).
        files: Every dataset file at the last checkpoint (outside `meta/benchtop`), path → size in bytes.
    """

    schema_version: Literal[1] = 1
    repo_id: str
    config: dict[str, JsonValue]
    episodes: tuple[dict[str, JsonValue], ...] = ()
    discarded: tuple[dict[str, JsonValue], ...] = ()
    complete: bool = False
    checkpoint: int = 0
    files: dict[str, int] = {}  # noqa: RUF012  (pydantic copies defaults; the model is frozen)


class DatasetRecorder:
    """Record a LeRobotDataset v3 one episode at a time (see the module docstring).

    Use `create` for a new dataset or `resume` to continue one, then `add_frame` for every step and
    `save_episode` or `discard_episode` at the end of each episode. Use it as a context manager (or call
    `close`): on exit an unfinished episode is dropped and the saved ones are checkpointed, also after Ctrl-C.

    Attributes:
        root: The dataset folder.
        repo_id: The dataset's LeRobot `repo_id`.
        log: The recording log as of the last checkpoint or save.

    Examples:
        >>> import numpy as np, tempfile
        >>> features = {
        ...     "observation.state": FeatureSpec("float32", (1,), ("x",)),
        ...     "action": FeatureSpec("float32", (1,), ("x",)),
        ... }
        >>> root = Path(tempfile.mkdtemp()) / "tiny"
        >>> with DatasetRecorder.create(
        ...     root, repo_id="local/tiny", fps=30, features=features, config={"task": "reach"}
        ... ) as rec:
        ...     for t in range(3):
        ...         x = np.array([t], dtype=np.float32)
        ...         rec.add_frame({"observation.state": x, "action": x, "task": "move"})
        ...     rec.save_episode({"seed": 0})
        0
        >>> DatasetRecorder.read_log(root).episodes
        ({'seed': 0},)
    """

    def __init__(self, root: Path, dataset: Any, log: RecordingLog) -> None:  # noqa: ANN401  (LeRobotDataset)
        """Use `create` or `resume`."""
        self.root = root
        self.repo_id = log.repo_id
        self.log = log
        self._dataset = dataset
        self._pending = 0
        self._closed = False

    # ------------------------------------------------------------------ opening

    @classmethod
    def create(
        cls,
        root: Path,
        *,
        repo_id: str,
        fps: int,
        features: Mapping[str, FeatureSpec],
        config: Mapping[str, JsonValue],
        robot_type: str | None = "so_follower",
    ) -> Self:
        """Start a new dataset in `root`, which must not exist yet (or be an empty folder).

        Args:
            root: The dataset folder to create.
            repo_id: LeRobot `repo_id`, e.g. `local/pick_place-demo`; stored in the metadata.
            fps: Frames per second.
            features: Feature key → spec. Cameras use dtype `video` (MP4) or `image` (PNG); do not mix both.
            config: The recording settings, checked again by `resume`.
            robot_type: Stored in `meta/info.json`; LeRobot's SO-101 follower is `so_follower`.

        Raises:
            BenchtopError: If `root` already holds files, or LeRobot rejects the features.
        """
        if root.exists() and any(root.iterdir()):
            raise BenchtopError(
                f"The dataset folder {root} already exists and is not empty.",
                cause="a dataset (or other files) is already there; a new recording never overwrites one.",
                fix=f"resume it with the same settings, choose another folder, or delete {root} first.",
            )
        camera_dtypes = {spec.dtype for spec in features.values() if spec.is_camera}
        if len(camera_dtypes) > 1:
            raise BenchtopError(
                "The features store some cameras as video and others as images.",
                cause="a LeRobotDataset stores every camera the same way.",
                fix="give every camera feature dtype `video` (smaller) or every one `image`.",
            )
        if root.exists():
            root.rmdir()  # empty: LeRobot creates the folder itself
        lerobot_features = {
            key: {"dtype": spec.dtype, "shape": spec.shape, "names": list(spec.names) if spec.names else None}
            for key, spec in features.items()
        }
        from lerobot.datasets import LeRobotDataset  # noqa: PLC0415  (lazy: imports torch)

        try:
            dataset = LeRobotDataset.create(
                repo_id,
                fps,
                lerobot_features,
                root=root,
                robot_type=robot_type,
                use_videos=camera_dtypes != {"image"},
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise BenchtopError(
                f"LeRobot could not create the dataset {repo_id!r}.",
                cause=f"the features or the repo id are not valid for LeRobotDataset v3 ({exc}).",
                fix="check the feature names and shapes, then run: benchtop doctor",
            ) from exc
        log = RecordingLog(repo_id=repo_id, config=dict(config))
        recorder = cls(root, dataset, log)
        recorder._write_log(log)
        return recorder

    @classmethod
    def exists(cls, root: Path) -> bool:
        """Whether `root` holds a dataset started by a `DatasetRecorder`."""
        return (root / LOG_FILE).is_file()

    @classmethod
    def read_log(cls, root: Path) -> RecordingLog:
        """Read the recording log of the dataset in `root`.

        Raises:
            BenchtopError: If there is no log, or it is damaged.
        """
        path = root / LOG_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise BenchtopError(
                f"{root} has no recording log ({LOG_FILE}).",
                cause="it was not recorded by Benchtop Lab, or its recording stopped before it began.",
                fix=f"record into a new folder, or delete {root} and record again.",
            ) from exc
        except (OSError, ValueError) as exc:
            raise BenchtopError(
                f"Could not read the recording log {path}.",
                cause=f"the file is damaged ({exc}).",
                fix=f"delete {root} and record again.",
            ) from exc
        try:
            return RecordingLog.model_validate(data)
        except ValidationError as exc:
            raise BenchtopError(
                f"The recording log {path} is not valid.",
                cause="; ".join(format_validation_error(exc)),
                fix=f"delete {root} and record again.",
            ) from exc

    @classmethod
    def resume(cls, root: Path, *, config: Mapping[str, JsonValue]) -> Self:
        """Continue the recording in `root` from its last checkpoint.

        Anything written after that checkpoint (a crash mid-way, a half-saved episode) is removed first.

        Args:
            root: The dataset folder.
            config: The recording settings; they must equal the ones the dataset was started with.

        Raises:
            BenchtopError: If there is no recording in `root`, the settings differ, or the files changed in a
                way a roll back cannot undo.
        """
        log = cls.read_log(root)
        changed = sorted(
            key for key in set(log.config) | set(config) if log.config.get(key) != config.get(key)
        )
        if changed:
            detail = ", ".join(
                f"{key}: {json.dumps(log.config.get(key))} then, {json.dumps(config.get(key))} now"
                for key in changed
            )
            raise BenchtopError(
                f"The settings differ from the ones {root} was recorded with ({detail}).",
                cause="every episode of a dataset is recorded the same way, so a resume keeps the settings.",
                fix="run the same command as before, or record into a new folder.",
            )
        _roll_back(root, log)
        dataset = _reopen(root, log.repo_id)
        log = log.model_copy(update={"complete": False})
        recorder = cls(root, dataset, log)
        recorder._write_log(log)
        return recorder

    # ------------------------------------------------------------------ recording

    @property
    def num_episodes(self) -> int:
        """Number of saved episodes."""
        return len(self.log.episodes)

    def add_frame(self, frame: dict[str, Any]) -> None:
        """Add one frame (feature key → value, plus `task`) to the current episode."""
        self._check_open()
        self._dataset.add_frame(frame)
        self._pending += 1

    def save_episode(self, metadata: Mapping[str, JsonValue]) -> int:
        """Save the current episode with its metadata; returns its episode index.

        Raises:
            BenchtopError: If the episode has no frames.
        """
        self._check_open()
        if self._pending == 0:
            raise BenchtopError(
                "Cannot save an episode without frames.",
                cause="save_episode() was called before any add_frame() for this episode.",
                fix="add the episode's frames first, or call discard_episode() to leave it out.",
            )
        with _quiet():
            self._dataset.save_episode()
        self._pending = 0
        self.log = self.log.model_copy(update={"episodes": (*self.log.episodes, dict(metadata))})
        return len(self.log.episodes) - 1

    def discard_episode(self, metadata: Mapping[str, JsonValue]) -> None:
        """Drop the current episode's frames and record why in the log."""
        self._check_open()
        self._clear_pending()
        self.log = self.log.model_copy(update={"discarded": (*self.log.discarded, dict(metadata))})

    def checkpoint(self) -> None:
        """Make everything saved so far durable: finalize, record the files, reopen.

        Raises:
            BenchtopError: If an episode is in progress (save or discard it first).
        """
        self._check_open()
        if self._pending:
            raise BenchtopError(
                "Cannot checkpoint in the middle of an episode.",
                cause=f"{self._pending} frames were added and not yet saved or discarded.",
                fix="call save_episode() or discard_episode() first.",
            )
        self._commit(complete=False)
        self._dataset = _reopen(self.root, self.repo_id)

    def close(self, *, complete: bool = False) -> None:
        """Drop an unfinished episode, checkpoint, and stop. Idempotent.

        Args:
            complete: Mark the recording finished in the log (a later resume still works, e.g. to add more).
        """
        if self._closed:
            return
        self._clear_pending()
        self._commit(complete=complete)
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ internals

    def _check_open(self) -> None:
        if self._closed:
            raise BenchtopError(
                f"The recorder for {self.root} is closed.",
                cause="close() was called, or the `with` block ended.",
                fix="open it again with DatasetRecorder.resume().",
            )

    def _clear_pending(self) -> None:
        if self._pending:
            self._dataset.clear_episode_buffer()
            self._pending = 0

    def _commit(self, *, complete: bool) -> None:
        self._dataset.finalize()
        number = self.log.checkpoint + 1
        backup = self.root / LOG_DIR / f"{_CHECKPOINT_DIR}{number}"
        if backup.exists():
            shutil.rmtree(backup)
        for rel in _MUTABLE:
            source = self.root / rel
            if source.is_file():
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, backup / rel)
        log = self.log.model_copy(
            update={"checkpoint": number, "files": _manifest(self.root), "complete": complete}
        )
        self._write_log(log)
        self.log = log
        for stale in (self.root / LOG_DIR).glob(f"{_CHECKPOINT_DIR}*"):
            if stale.name != backup.name:
                shutil.rmtree(stale, ignore_errors=True)

    def _write_log(self, log: RecordingLog) -> None:
        path = self.root / LOG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(log.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Hide the per-episode chatter of saving: `datasets` progress bars, FFmpeg and SVT-AV1 info lines.

    FFmpeg warnings and all errors still show. `SVT_LOG` is read by the AV1 encoder (also in LeRobot's
    encoder worker processes, which inherit the environment); a value the user set is kept.
    """
    import av.logging  # noqa: PLC0415  (lazy: LeRobot's video dependency)
    from datasets.utils import logging as hf_logging  # type: ignore[import-untyped]  # noqa: PLC0415

    was_enabled = hf_logging.is_progress_bar_enabled()
    av_level = av.logging.get_level()
    svt = os.environ.get("SVT_LOG")
    hf_logging.disable_progress_bar()
    av.logging.set_level(av.logging.WARNING)
    os.environ.setdefault("SVT_LOG", _SVT_ERRORS)
    try:
        yield
    finally:
        if was_enabled:
            hf_logging.enable_progress_bar()
        av.logging.set_level(av_level)
        if svt is None:
            os.environ.pop("SVT_LOG", None)


def _reopen(root: Path, repo_id: str) -> Any:  # noqa: ANN401  (LeRobotDataset)
    """LeRobot's writer for an existing dataset; new episodes go to new files."""
    from lerobot.datasets import LeRobotDataset  # noqa: PLC0415  (lazy: imports torch)

    return LeRobotDataset.resume(repo_id, root=root)


def _manifest(root: Path) -> dict[str, int]:
    """Every file under `root` outside the recorder's own folder, as a POSIX path → size in bytes."""
    files: dict[str, int] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_file() and rel.parts[:2] != LOG_DIR.parts:
            files[rel.as_posix()] = path.stat().st_size
    return files


def _roll_back(root: Path, log: RecordingLog) -> None:
    """Return the files in `root` to the state of the log's last checkpoint."""
    backup = root / LOG_DIR / f"{_CHECKPOINT_DIR}{log.checkpoint}"
    mutable = {rel.as_posix() for rel in _MUTABLE}
    current = _manifest(root)
    missing = sorted(set(log.files) - set(current) - mutable)
    changed = sorted(
        rel
        for rel, size in log.files.items()
        if rel in current and rel not in mutable and current[rel] != size
    )
    if missing or changed:
        listed = ", ".join((missing + changed)[:3])
        raise BenchtopError(
            f"The dataset in {root} changed since its last checkpoint, beyond a roll back ({listed}).",
            cause="files of saved episodes were deleted or edited outside Benchtop Lab.",
            fix=f"delete {root} and record again.",
        )
    for name in sorted(set(current) - set(log.files)):
        (root / name).unlink()
    for rel in _MUTABLE:
        saved = backup / rel
        if saved.is_file():
            shutil.copy2(saved, root / rel)
        elif rel.as_posix() not in log.files:
            (root / rel).unlink(missing_ok=True)
    for folder in sorted(
        (p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True
    ):
        with contextlib.suppress(OSError):
            folder.rmdir()  # only empty folders, e.g. a crashed episode's temporary images
