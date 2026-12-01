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
from typing import TYPE_CHECKING, Any, Literal, Self

from pydantic import JsonValue, ValidationError

from benchtop_core.compat._recorder_files import (
    LOG_FILE,
    drop_stale_snapshots,
    lock,
    manifest,
    quiet,
    reopen,
    roll_back,
    snapshot,
)
from benchtop_core.errors import BenchtopError
from benchtop_core.schema import VersionedModel, format_validation_error

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from types import TracebackType
    from typing import IO

    from benchtop_core.compat._datasets import FeatureSpec

__all__ = ["LOG_FILE", "DatasetRecorder", "RecordingLog", "manifest"]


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
        >>> from pathlib import Path
        >>> from benchtop_core.compat import DatasetRecorder, FeatureSpec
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

    def __init__(
        self,
        root: Path,
        dataset: Any,  # noqa: ANN401  (LeRobotDataset)
        log: RecordingLog,
        held: IO[str] | None = None,
    ) -> None:
        """Use `create` or `resume`."""
        self.root = root
        self.repo_id = log.repo_id
        self.log = log
        self._dataset = dataset
        self._lock = held
        self._pending = 0
        self._saving = False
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
        held = lock(root)
        try:
            # Checkpoint 0: an empty dataset, so a crash before the first checkpoint still rolls back cleanly.
            log = RecordingLog(repo_id=repo_id, config=dict(config), files=snapshot(root, 0))
            recorder = cls(root, dataset, log, held)
            recorder._write_log(log)
        except BaseException:
            if held is not None:
                held.close()
            raise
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
        if not cls.exists(root):
            cls.read_log(root)  # raises the "no recording log" error, without creating a lock file there
        # Lock before reading the log: a recorder that closes in between would otherwise leave this one
        # rolling back to a checkpoint the other has already replaced.
        held = lock(root)
        try:
            return cls._resume_locked(root, config, held)
        except BaseException:
            if held is not None:
                held.close()
            raise

    @classmethod
    def _resume_locked(cls, root: Path, config: Mapping[str, JsonValue], held: IO[str] | None) -> Self:
        log = cls.read_log(root)
        if not (root / LOG_FILE).parent.joinpath(f"checkpoint-{log.checkpoint}").is_dir():
            raise BenchtopError(
                f"The recording in {root} has no backup for its checkpoint {log.checkpoint}.",
                cause="it was recorded by an older Benchtop Lab, or files in meta/benchtop were deleted.",
                fix=f"delete {root} and record again.",
            )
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
                cause="every episode of a dataset is recorded the same way, so a resume keeps the settings "
                "(a different software version counts as a different setting).",
                fix="run the same command as before (with the same Benchtop Lab version), or record into "
                "a new folder.",
            )
        roll_back(root, log.checkpoint, log.files)
        dataset = reopen(root, log.repo_id)
        log = log.model_copy(update={"complete": False})
        recorder = cls(root, dataset, log, held)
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
        # LeRobot writes the frames before it encodes the videos and updates its metadata; if that is
        # interrupted, the episode is half on disk. `_saving` stays set then, and `close` leaves the files for
        # the next resume to roll back instead of checkpointing them.
        self._saving = True
        with quiet():
            self._dataset.save_episode()
        self.log = self.log.model_copy(update={"episodes": (*self.log.episodes, dict(metadata))})
        self._pending = 0
        self._saving = False  # last: until here an interrupt leaves the episode to the roll back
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
        self._dataset = reopen(self.root, self.repo_id)

    def close(self, *, complete: bool = False) -> None:
        """Drop an unfinished episode, checkpoint, and stop. Idempotent.

        If a `save_episode` was interrupted, nothing is checkpointed: the dataset on disk stays as it was at
        the last checkpoint plus a half-saved episode, which the next `resume` removes.

        Args:
            complete: Mark the recording finished in the log (a later resume still works, e.g. to add more).
        """
        if self._closed:
            return
        try:
            if self._saving:
                # Close LeRobot's files now, so a later garbage collection cannot write to them after a resume
                # in the same process has started new ones; the roll back deletes them.
                with contextlib.suppress(Exception):
                    self._dataset.finalize()
            else:
                self._clear_pending()
                self._commit(complete=complete)
        finally:
            self._closed = True
            if self._lock is not None:
                self._lock.close()
                self._lock = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            self.close()
        except Exception as error:
            if exc is None:
                raise
            exc.add_note(f"While closing the recorder after this error, another failed: {error}")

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
        files = snapshot(self.root, number)
        log = self.log.model_copy(update={"checkpoint": number, "files": files, "complete": complete})
        self._write_log(log)
        self.log = log
        drop_stale_snapshots(self.root, number)

    def _write_log(self, log: RecordingLog) -> None:
        path = self.root / LOG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(log.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
